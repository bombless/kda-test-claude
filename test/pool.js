'use strict';

/**
 * 检查：多 worker 数据并行算出的梯度 == 单线程算出的梯度。
 */

const { KDAModel } = require('../src/kda');
const { SerialBackend, PoolBackend } = require('../src/train');

(async () => {
  const cfg = { vocab: 32, dModel: 16, heads: 2, headDim: 8, convSize: 4, gateRank: 8, ffnHidden: 24, maxLen: 32 };
  const seqLen = 32;
  const probe = new KDAModel(cfg);
  const params = new Float64Array(new SharedArrayBuffer(8 * probe.nParams));
  const model = new KDAModel(cfg, { params }).init(3);

  const tokens = new Int32Array(new SharedArrayBuffer(4 * 400));
  for (let i = 0; i < tokens.length; i++) tokens[i] = (i * 7 + ((i * i) % 5)) % cfg.vocab;
  const isPunct = new Uint8Array(cfg.vocab);
  for (const id of [1, 5, 9, 17]) isPunct[id] = 1;

  const starts = [0, 40, 85, 120, 200, 250, 300, 350];
  const scale = 1 / (starts.length * seqLen);

  const serial = new SerialBackend(model, tokens, isPunct, seqLen);
  const lossSerial = await serial.step(starts, scale);
  const gSerial = Float64Array.from(model.grads);

  const pool = new PoolBackend(model, cfg, tokens, isPunct, seqLen, 3);
  const lossPool = await pool.step(starts, scale);
  const gPool = Float64Array.from(model.grads);
  await pool.close();

  let maxDiff = 0, maxG = 0;
  for (let i = 0; i < gSerial.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(gSerial[i] - gPool[i]));
    maxG = Math.max(maxG, Math.abs(gSerial[i]));
  }
  console.log(`损失  单线程 ${lossSerial.toFixed(10)}  多线程 ${lossPool.toFixed(10)}`);
  console.log(`梯度  最大|g| ${maxG.toExponential(2)}  两种方式最大差异 ${maxDiff.toExponential(2)}`);
  if (Math.abs(lossSerial - lossPool) > 1e-9 || maxDiff > 1e-12) {
    console.error('多线程与单线程梯度不一致 ✗');
    process.exit(1);
  }
  console.log('多线程梯度与单线程一致 ✓');
})();
