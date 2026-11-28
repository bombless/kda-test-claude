'use strict';

/**
 * 梯度检验：用中心差分逐个参数核对手写反向传播。
 * 用法：npm test
 */

const { KDAModel, mulberry32 } = require('../src/kda');

const cfg = { vocab: 13, dModel: 8, heads: 2, headDim: 4, convSize: 3, gateRank: 3, ffnHidden: 6, maxLen: 9 };
const model = new KDAModel(cfg).init(42);

// 打乱一些"常量初始化"的参数，避免梯度检验恰好落在对称点上
const rng = mulberry32(7);
for (const s of model.specs) {
  if (s.init.kind === 'const') for (const i of model.p[s.name].keys()) model.p[s.name][i] += 0.3 * (rng() - 0.5);
}
model.p.bhead[0] = 0.2;
model.p.wfb.forEach((_, i) => { model.p.wfb[i] = 0.5 * (rng() - 0.5); }); // 让衰减门不那么"平"

const T = 9;
const tok = Int32Array.from({ length: T }, () => Math.floor(rng() * cfg.vocab));
const labels = Uint8Array.from({ length: T }, () => (rng() < 0.4 ? 1 : 0));

const lossOnly = () => {
  model.grads.fill(0);
  return model.lossAndGrad(tok, labels, T, 1);
};

model.grads.fill(0);
model.lossAndGrad(tok, labels, T, 1);
const analytic = Float64Array.from(model.grads);

const h = 1e-6;
let worst = 0, checked = 0, failures = 0;
const perTensor = [];
for (const s of model.specs) {
  let tensorWorst = 0, absWorst = 0, gmax = 0;
  for (let i = 0; i < s.size; i++) {
    const idx = s.offset + i;
    const old = model.params[idx];
    model.params[idx] = old + h; const lp = lossOnly();
    model.params[idx] = old - h; const lm = lossOnly();
    model.params[idx] = old;
    const num = (lp - lm) / (2 * h);
    const ana = analytic[idx];
    const err = Math.abs(num - ana) / Math.max(1e-6, Math.abs(num) + Math.abs(ana));
    // 绝对误差极小的（梯度≈0）不算
    const bad = err > 1e-4 && Math.abs(num - ana) > 1e-8;
    if (bad) failures++;
    tensorWorst = Math.max(tensorWorst, err);
    absWorst = Math.max(absWorst, Math.abs(num - ana));
    gmax = Math.max(gmax, Math.abs(ana));
    checked++;
  }
  worst = Math.max(worst, tensorWorst);
  perTensor.push([s.name, s.size, tensorWorst, absWorst, gmax]);
}

console.log('张量      参数数   最大|梯度|   最大绝对误差   最大相对误差');
for (const [name, size, e, a, gm] of perTensor) {
  console.log(`${name.padEnd(8)} ${String(size).padStart(6)}   ${gm.toExponential(2)}   ${a.toExponential(2)}     ${e.toExponential(2)}`);
}
console.log(`\n共检查 ${checked} 个参数，最大相对误差 ${worst.toExponential(2)}，失败 ${failures} 个`);
if (failures > 0) { console.error('梯度检验失败'); process.exit(1); }
console.log('梯度检验通过 ✓');
