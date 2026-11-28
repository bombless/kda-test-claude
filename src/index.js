'use strict';

/**
 * npm start：整套流程跑一遍，然后监听 TCP 端口展示每个标点符号的预测性能。
 *
 *   1. 读取 tinyShakespeare，按 90/5/5 连续切成 train/val/test
 *   2. 在 train 上训练 512 词元的 BPE（标点永远单独成词元）
 *   3. 训练单层 KDA 模型：给定前缀，预测下一个词元是不是标点
 *   4. 在 val 上挑阈值，在 test 上算整体与逐标点的指标
 *   5. 监听 TCP 端口，连上来就把报告发过去
 *
 * 环境变量：PORT(7777) HOST(127.0.0.1) STEPS BATCH SEQ_LEN LR WORKERS SEED
 */

const os = require('os');
const { loadText, splitText } = require('./data');
const { BPETokenizer } = require('./tokenizer');
const { train } = require('./train');
const { predictAll, evaluate, pickThreshold, rocAuc, fitBigramBaseline, formatReport } = require('./metrics');
const { serveReport } = require('./server');

const env = process.env;
const cpus = typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length;

const CFG = {
  port: Number(env.PORT || 7777),
  host: env.HOST || '127.0.0.1',
  seed: Number(env.SEED || 1),
  vocab: 512,
  seqLen: Number(env.SEQ_LEN || 128),
  batch: Number(env.BATCH || 16),
  steps: Number(env.STEPS || 1200),
  lr: Number(env.LR || 3e-3),
  workers: Number(env.WORKERS || Math.min(8, cpus)),
  model: { dModel: 64, heads: 4, headDim: 16, convSize: 4, gateRank: 16, ffnHidden: 128 },
};
CFG.workers = Math.max(1, Math.min(CFG.workers, CFG.batch));

const t0 = Date.now();
const log = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1).padStart(6)}s] ${s}`);

async function main() {
  log('1/5 读取数据');
  const text = await loadText(log);
  const { train: trText, val: vaText, test: teText } = splitText(text);
  log(`    ${text.length.toLocaleString('en-US')} 个字符 → train ${trText.length.toLocaleString('en-US')} / val ${vaText.length.toLocaleString('en-US')} / test ${teText.length.toLocaleString('en-US')}`);

  log(`2/5 训练 BPE 分词器（词表 ${CFG.vocab}）`);
  const tok = BPETokenizer.train(trText, text, CFG.vocab);
  const puncts = tok.punctIds().map((id) => JSON.stringify(tok.vocab[id]).slice(1, -1));
  log(`    词表大小 ${tok.size}，其中标点词元 ${puncts.length} 个: ${puncts.join(' ')}`);

  // 训练集放在 SharedArrayBuffer 上，供 worker 线程共享
  const trIds = tok.encode(trText);
  const trainTokens = new Int32Array(new SharedArrayBuffer(4 * trIds.length));
  trainTokens.set(trIds);
  const valTokens = tok.encode(vaText);
  const testTokens = tok.encode(teText);
  log(`    词元数 train ${trainTokens.length.toLocaleString('en-US')} / val ${valTokens.length.toLocaleString('en-US')} / test ${testTokens.length.toLocaleString('en-US')}，` +
    `平均每词元 ${(trText.length / trainTokens.length).toFixed(2)} 个字符`);
  const preview = tok.decode(trainTokens.subarray(0, 24));
  log(`    示例: ${JSON.stringify(preview)}`);

  let nPos = 0;
  for (let i = 1; i < trainTokens.length; i++) nPos += tok.isPunct[trainTokens[i]];
  const prior = nPos / (trainTokens.length - 1);
  log(`    训练集里"下一个词元是标点"的比例 ${(100 * prior).toFixed(1)}%`);

  log('3/5 训练单层 KDA');
  const modelCfg = { ...CFG.model, vocab: tok.size, maxLen: CFG.seqLen };
  const evalFn = (model) => {
    const ev = predictAll(model, valTokens, tok.isPunct, CFG.seqLen);
    let loss = 0;
    for (let i = 0; i < ev.probs.length; i++) {
      const p = Math.min(Math.max(ev.probs[i], 1e-12), 1 - 1e-12);
      loss -= ev.labels[i] ? Math.log(p) : Math.log(1 - p);
    }
    const auc = rocAuc(ev.probs, ev.labels);
    return { text: `loss ${(loss / ev.probs.length).toFixed(4)}  ROC-AUC ${auc.toFixed(4)}`, score: auc };
  };
  const { model, finalLoss, seconds, bestStep } = await train({
    tokens: trainTokens, isPunct: tok.isPunct, modelCfg, prior, seed: CFG.seed, log, evalFn,
    hp: {
      steps: CFG.steps, batch: CFG.batch, seqLen: CFG.seqLen, lr: CFG.lr,
      warmup: Math.min(100, Math.floor(CFG.steps / 10)), workers: CFG.workers,
      clip: 1.0, weightDecay: 0.01, logEvery: Math.max(1, Math.floor(CFG.steps / 24)),
      evalEvery: Math.max(1, Math.floor(CFG.steps / 8)),
    },
  });

  log('4/5 评估：在 val 上选阈值，在 test 上统计');
  const valEv = predictAll(model, valTokens, tok.isPunct, CFG.seqLen);
  const thr = pickThreshold(valEv.probs, valEv.labels);
  const testEv = predictAll(model, testTokens, tok.isPunct, CFG.seqLen);
  const test = evaluate(tok, testEv, thr);

  const baselineFn = fitBigramBaseline(trainTokens, tok.isPunct, tok.size);
  const bp = baselineFn(testTokens);
  const baseline = {
    auc: rocAuc(bp, testEv.labels),
    ap: require('./metrics').averagePrecision(bp, testEv.labels),
  };

  const report = formatReport({
    meta: {
      ...model.cfg, nParams: model.nParams, steps: CFG.steps, batch: CFG.batch, seqLen: CFG.seqLen,
      trainSeconds: seconds, finalLoss, bestStep,
    },
    test, baseline,
  });
  console.log('\n' + report);

  log(`5/5 监听 TCP ${CFG.host}:${CFG.port}`);
  await serveReport(report, { port: CFG.port, host: CFG.host }, log);
  log(`    就绪。试试:  nc ${CFG.host} ${CFG.port}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
