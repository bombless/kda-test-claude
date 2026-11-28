'use strict';

// 数据并行训练的 worker：与主线程共享参数（只读）、各自持有一份梯度缓冲区。
const { parentPort, workerData } = require('worker_threads');
const { KDAModel } = require('./kda');

const { cfg, seqLen, isPunct, paramsSab, gradsSab, tokensSab } = workerData;
const model = new KDAModel(cfg, { params: new Float64Array(paramsSab), grads: new Float64Array(gradsSab) });
const tokens = new Int32Array(tokensSab);
const labels = new Uint8Array(seqLen);

parentPort.on('message', ({ starts, gradScale }) => {
  model.grads.fill(0);
  let loss = 0;
  for (const s of starts) {
    for (let t = 0; t < seqLen; t++) labels[t] = isPunct[tokens[s + t + 1]];
    loss += model.lossAndGrad(tokens.subarray(s, s + seqLen), labels, seqLen, gradScale);
  }
  parentPort.postMessage({ loss });
});
