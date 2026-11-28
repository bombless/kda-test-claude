'use strict';

const path = require('path');
const { Worker } = require('worker_threads');
const { KDAModel, mulberry32 } = require('./kda');

/** 用 isPunct 查表，把 tokens[s+1 .. s+T] 变成标签 */
function fillLabels(tokens, isPunct, s, T, labels) {
  for (let t = 0; t < T; t++) labels[t] = isPunct[tokens[s + t + 1]];
}

// ------------------------------------------------------------------ 后端

/** 单线程：直接在当前线程里算一个 batch 的梯度 */
class SerialBackend {
  constructor(model, tokens, isPunct, seqLen) {
    this.model = model; this.tokens = tokens; this.isPunct = isPunct; this.seqLen = seqLen;
    this.labels = new Uint8Array(seqLen);
  }
  async step(starts, gradScale) {
    const { model, tokens, isPunct, seqLen, labels } = this;
    model.grads.fill(0);
    let loss = 0;
    for (const s of starts) {
      fillLabels(tokens, isPunct, s, seqLen, labels);
      loss += model.lossAndGrad(tokens.subarray(s, s + seqLen), labels, seqLen, gradScale);
    }
    return loss;
  }
  async close() {}
}

/** 多线程数据并行：参数放在 SharedArrayBuffer，每个 worker 算自己那份样本的梯度，主线程求和后更新 */
class PoolBackend {
  constructor(model, cfg, tokens, isPunct, seqLen, nWorkers) {
    this.model = model;
    this.workers = [];
    this.grads = [];
    this.pending = [];
    for (let i = 0; i < nWorkers; i++) {
      const gradsSab = new SharedArrayBuffer(8 * model.nParams);
      this.grads.push(new Float64Array(gradsSab));
      const w = new Worker(path.join(__dirname, 'worker.js'), {
        workerData: {
          cfg, seqLen, isPunct,
          paramsSab: model.params.buffer, gradsSab, tokensSab: tokens.buffer,
        },
      });
      const slot = { resolve: null, reject: null };
      w.on('message', (m) => slot.resolve && slot.resolve(m.loss));
      w.on('error', (e) => slot.reject && slot.reject(e));
      this.workers.push(w);
      this.pending.push(slot);
    }
  }
  async step(starts, gradScale) {
    const n = this.workers.length;
    const jobs = this.workers.map((w, i) => new Promise((resolve, reject) => {
      this.pending[i].resolve = resolve;
      this.pending[i].reject = reject;
      w.postMessage({ starts: starts.filter((_, k) => k % n === i), gradScale });
    }));
    const losses = await Promise.all(jobs);
    const g = this.model.grads;
    g.fill(0);
    for (const wg of this.grads) for (let i = 0; i < g.length; i++) g[i] += wg[i];
    return losses.reduce((a, b) => a + b, 0);
  }
  async close() { await Promise.all(this.workers.map((w) => w.terminate())); }
}

// ------------------------------------------------------------------ AdamW

class AdamW {
  constructor(model, { beta1 = 0.9, beta2 = 0.99, eps = 1e-8, weightDecay = 0.01 } = {}) {
    this.model = model;
    this.b1 = beta1; this.b2 = beta2; this.eps = eps; this.wd = weightDecay;
    this.m = new Float64Array(model.nParams);
    this.v = new Float64Array(model.nParams);
    this.t = 0;
  }
  step(lr) {
    const { params, grads, specs } = this.model;
    const { m, v, b1, b2, eps } = this;
    this.t++;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    for (const s of specs) {
      const wd = s.decay ? this.wd : 0;
      for (let i = s.offset; i < s.offset + s.size; i++) {
        const g = grads[i];
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        params[i] -= lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + eps) + wd * params[i]);
      }
    }
  }
}

function clipGradNorm(grads, maxNorm) {
  let s = 0;
  for (let i = 0; i < grads.length; i++) s += grads[i] * grads[i];
  const norm = Math.sqrt(s);
  if (norm > maxNorm) {
    const k = maxNorm / (norm + 1e-12);
    for (let i = 0; i < grads.length; i++) grads[i] *= k;
  }
  return norm;
}

// ------------------------------------------------------------------ 训练

/**
 * @param {object} o
 * @param {Int32Array} o.tokens   训练集词元（若 workers>1 必须建立在 SharedArrayBuffer 上）
 * @param {Uint8Array} o.isPunct
 * @param {object} o.modelCfg     模型配置
 * @param {number} o.seed
 * @param {object} o.hp           { steps, batch, seqLen, lr, warmup, workers, clip, weightDecay, logEvery, evalEvery }
 * @param {(model: KDAModel, step: number) => {text: string, score: number}} [o.evalFn]  周期性验证；score 越大越好，训练结束时恢复得分最高的检查点
 * @param {(s: string) => void} o.log
 */
async function train({ tokens, isPunct, modelCfg, prior, seed, hp, evalFn, log }) {
  const probe = new KDAModel(modelCfg);
  const nParams = probe.nParams;
  const useWorkers = hp.workers > 1;
  const params = useWorkers ? new Float64Array(new SharedArrayBuffer(8 * nParams)) : undefined;
  const model = new KDAModel(modelCfg, params ? { params } : {}).init(seed);
  model.setPrior(prior);

  const backend = useWorkers
    ? new PoolBackend(model, modelCfg, tokens, isPunct, hp.seqLen, hp.workers)
    : new SerialBackend(model, tokens, isPunct, hp.seqLen);
  const opt = new AdamW(model, { weightDecay: hp.weightDecay });
  const rng = mulberry32(seed + 1);

  const N = tokens.length;
  const maxStart = N - 1 - hp.seqLen; // 需要 tokens[s .. s+seqLen]
  const perStep = hp.batch * hp.seqLen;
  log(`参数量 ${nParams.toLocaleString('en-US')}，${useWorkers ? hp.workers + ' 个 worker 线程' : '单线程'}，` +
    `每步 ${hp.batch}×${hp.seqLen}=${perStep} 个位置，共 ${hp.steps} 步（≈ ${(hp.steps * perStep / N).toFixed(1)} 个 epoch）`);

  const t0 = Date.now();
  let windowLoss = 0, windowSteps = 0, finalLoss = NaN;
  const best = { score: -Infinity, step: 0, params: null };
  const recent = [];
  for (let step = 1; step <= hp.steps; step++) {
    const starts = Array.from({ length: hp.batch }, () => Math.floor(rng() * (maxStart + 1)));
    const lossSum = await backend.step(starts, 1 / perStep);
    const gnorm = clipGradNorm(model.grads, hp.clip);
    // 线性 warmup + 余弦衰减到 10%
    const prog = Math.min(1, step / hp.steps);
    const lr = hp.lr * Math.min(1, step / hp.warmup) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * prog)));
    opt.step(lr);

    const loss = lossSum / perStep;
    if (!Number.isFinite(loss)) throw new Error(`第 ${step} 步损失不是有限数（${loss}），训练发散`);
    windowLoss += loss; windowSteps++;
    recent.push(loss); if (recent.length > 50) recent.shift();

    if (step % hp.logEvery === 0 || step === hp.steps) {
      const el = (Date.now() - t0) / 1000;
      const eta = (el / step) * (hp.steps - step);
      log(`step ${String(step).padStart(5)}/${hp.steps}  loss ${(windowLoss / windowSteps).toFixed(4)}  ` +
        `lr ${lr.toExponential(1)}  |g| ${gnorm.toFixed(2)}  ${(step * perStep / el).toFixed(0)} tok/s  ` +
        `已用 ${el.toFixed(0)}s 剩余≈${eta.toFixed(0)}s`);
      windowLoss = 0; windowSteps = 0;
    }
    if (evalFn && hp.evalEvery && (step % hp.evalEvery === 0 || step === hp.steps)) {
      const r = evalFn(model, step);
      const better = r.score > best.score;
      if (better) { best.score = r.score; best.step = step; best.params = Float64Array.from(model.params); }
      log(`  验证 @${step}: ${r.text}${better ? '  ← 最佳' : ''}`);
    }
  }
  if (best.params) {
    model.params.set(best.params);
    log(`恢复验证集上最佳的检查点（step ${best.step}）`);
  }
  finalLoss = recent.reduce((a, b) => a + b, 0) / recent.length;
  const seconds = (Date.now() - t0) / 1000;
  await backend.close();
  return { model, finalLoss, seconds, bestStep: best.step };
}

module.exports = { train, SerialBackend, PoolBackend };
