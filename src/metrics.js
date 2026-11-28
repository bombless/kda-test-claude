'use strict';

const { BPETokenizer } = require('./tokenizer');

/**
 * 在一段词元序列上做预测：对每个位置 t 预测"tokens[t+1] 是不是标点"。
 * 用不重叠的窗口（长度 seqLen）扫过整段序列。
 * 返回 { probs, labels, next }，三者按位置对齐。
 */
function predictAll(model, tokens, isPunct, seqLen) {
  const n = tokens.length - 1; // 有"下一个词元"的位置数
  const probs = new Float64Array(n);
  const labels = new Uint8Array(n);
  const next = new Int32Array(n);
  const buf = new Float64Array(seqLen);
  for (let s = 0; s < n; s += seqLen) {
    const T = Math.min(seqLen, n - s);
    model.predict(tokens.subarray(s, s + T), T, buf);
    for (let t = 0; t < T; t++) {
      probs[s + t] = buf[t];
      next[s + t] = tokens[s + t + 1];
      labels[s + t] = isPunct[tokens[s + t + 1]];
    }
  }
  return { probs, labels, next };
}

function bce(probs, labels) {
  let s = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Math.min(Math.max(probs[i], 1e-12), 1 - 1e-12);
    s -= labels[i] ? Math.log(p) : Math.log(1 - p);
  }
  return s / probs.length;
}

/** ROC-AUC（Mann–Whitney，并列取平均秩） */
function rocAuc(scores, labels) {
  const n = scores.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[a] - scores[b]);
  let nPos = 0, rankSum = 0;
  for (let i = 0; i < n;) {
    let j = i;
    while (j + 1 < n && scores[idx[j + 1]] === scores[idx[i]]) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) if (labels[idx[k]]) { nPos++; rankSum += avgRank; }
    i = j + 1;
  }
  const nNeg = n - nPos;
  if (nPos === 0 || nNeg === 0) return NaN;
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/** 平均精度（PR 曲线下面积的一种估计） */
function averagePrecision(scores, labels) {
  const n = scores.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  let nPos = 0;
  for (let i = 0; i < n; i++) nPos += labels[i];
  let tp = 0, ap = 0;
  for (let r = 0; r < n; r++) {
    if (labels[idx[r]]) { tp++; ap += tp / (r + 1); }
  }
  return nPos ? ap / nPos : NaN;
}

function confusion(probs, labels, thr) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < probs.length; i++) {
    const pred = probs[i] >= thr;
    if (pred && labels[i]) tp++;
    else if (pred) fp++;
    else if (labels[i]) fn++;
    else tn++;
  }
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { tp, fp, tn, fn, precision, recall, f1, accuracy: (tp + tn) / probs.length };
}

/** 在验证集上选一个使 F1 最大的阈值 */
function pickThreshold(probs, labels) {
  let best = 0.5, bestF1 = -1;
  for (let thr = 0.02; thr < 0.98; thr += 0.01) {
    const { f1 } = confusion(probs, labels, thr);
    if (f1 > bestF1) { bestF1 = f1; best = thr; }
  }
  return best;
}

/** 基线：只看当前词元的 P(下一个是标点 | 当前词元)，在训练集上统计 */
function fitBigramBaseline(tokens, isPunct, vocab) {
  const pos = new Float64Array(vocab), tot = new Float64Array(vocab);
  let allPos = 0;
  for (let i = 0; i + 1 < tokens.length; i++) {
    tot[tokens[i]]++;
    if (isPunct[tokens[i + 1]]) { pos[tokens[i]]++; allPos++; }
  }
  const prior = allPos / (tokens.length - 1);
  const table = new Float64Array(vocab);
  for (let v = 0; v < vocab; v++) table[v] = (pos[v] + prior * 2) / (tot[v] + 2); // 拉普拉斯式平滑
  return (tokens) => Float64Array.from({ length: tokens.length - 1 }, (_, i) => table[tokens[i]]);
}

/** 对每个标点词元：以"该标点出现"为正例、"下一个词元不是任何标点"为负例的指标 */
function perMarkReport(tok, ev, thr) {
  const { probs, labels, next } = ev;
  const negScores = [];
  for (let i = 0; i < probs.length; i++) if (!labels[i]) negScores.push(probs[i]);
  negScores.sort((a, b) => a - b);
  const lowerBound = (x) => { let lo = 0, hi = negScores.length; while (lo < hi) { const m = (lo + hi) >> 1; if (negScores[m] < x) lo = m + 1; else hi = m; } return lo; };
  const upperBound = (x) => { let lo = 0, hi = negScores.length; while (lo < hi) { const m = (lo + hi) >> 1; if (negScores[m] <= x) lo = m + 1; else hi = m; } return lo; };

  let totalPos = 0;
  for (let i = 0; i < labels.length; i++) totalPos += labels[i];

  const rows = [];
  for (const id of tok.punctIds()) {
    let support = 0, hit = 0, sumP = 0, aucSum = 0;
    for (let i = 0; i < probs.length; i++) {
      if (next[i] !== id) continue;
      support++;
      sumP += probs[i];
      if (probs[i] >= thr) hit++;
      const lo = lowerBound(probs[i]), hi = upperBound(probs[i]);
      aucSum += (lo + 0.5 * (hi - lo)) / negScores.length;
    }
    const ch = tok.vocab[id];
    rows.push({
      id, token: ch, name: BPETokenizer.punctName(ch), support,
      share: totalPos ? support / totalPos : 0,
      recall: support ? hit / support : NaN,
      meanProb: support ? sumP / support : NaN,
      auc: support ? aucSum / support : NaN,
    });
  }
  rows.sort((a, b) => b.support - a.support || a.id - b.id);
  return rows;
}

function evaluate(tok, ev, thr) {
  const c = confusion(ev.probs, ev.labels, thr);
  let pos = 0;
  for (let i = 0; i < ev.labels.length; i++) pos += ev.labels[i];
  return {
    n: ev.labels.length,
    positives: pos,
    baseRate: pos / ev.labels.length,
    loss: bce(ev.probs, ev.labels),
    auc: rocAuc(ev.probs, ev.labels),
    ap: averagePrecision(ev.probs, ev.labels),
    threshold: thr,
    ...c,
    perMark: perMarkReport(tok, ev, thr),
  };
}

// ------------------------------------------------------------ 文本格式化

const pct = (x) => (Number.isFinite(x) ? (100 * x).toFixed(1).padStart(5) + '%' : '    - ');
const num = (x, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : '  -  ');
const show = (s) => JSON.stringify(s).slice(1, -1);

function formatReport(info) {
  const { meta, test, baseline } = info;
  const L = [];
  L.push('=== 1-layer KDA punctuation predictor — held-out test report ===');
  L.push(`model     : 1 x KDA block (Kimi Delta Attention + SwiGLU), d_model=${meta.dModel}, ` +
    `heads=${meta.heads} x ${meta.headDim}, vocab=${meta.vocab}, params=${meta.nParams.toLocaleString('en-US')}`);
  L.push(`training  : ${meta.steps} steps x ${meta.batch} seqs x ${meta.seqLen} tokens, ${meta.trainSeconds.toFixed(0)}s, ` +
    `final train loss ${num(meta.finalLoss, 4)}, checkpoint = step ${meta.bestStep} (best val ROC-AUC)`);
  L.push(`task      : at each position, is the NEXT token a punctuation mark?  (test: ${test.n.toLocaleString('en-US')} positions, ` +
    `${test.positives.toLocaleString('en-US')} positive = ${pct(test.baseRate).trim()})`);
  L.push(`threshold : ${num(test.threshold, 2)} (picked on the validation split to maximise F1)`);
  L.push('');
  L.push('overall');
  L.push(`  accuracy ${pct(test.accuracy).trim()}   precision ${pct(test.precision).trim()}   recall ${pct(test.recall).trim()}   ` +
    `F1 ${num(test.f1)}   ROC-AUC ${num(test.auc)}   AP ${num(test.ap)}   BCE ${num(test.loss, 4)}`);
  L.push(`  (bigram baseline: P(punct | current token) -> ROC-AUC ${num(baseline.auc)}, AP ${num(baseline.ap)}; ` +
    `"always negative" accuracy ${pct(1 - test.baseRate).trim()})`);
  L.push('');
  L.push('per punctuation mark  (positives = positions whose next token is that mark; negatives = next token is NOT punctuation)');
  L.push('  mark  name           support   share   recall@thr   mean P   AUC-vs-neg');
  L.push('  ----  -------------  -------  ------  -----------  -------  ----------');
  for (const r of test.perMark) {
    L.push(`  ${('"' + show(r.token) + '"').padEnd(4)}  ${r.name.padEnd(13)}  ${String(r.support).padStart(7)}  ${pct(r.share)}  ` +
      `${pct(r.recall).padStart(11)}  ${num(r.meanProb).padStart(7)}  ${num(r.auc).padStart(10)}` +
      (r.support === 0 ? '   (never occurs in the test split)' : ''));
  }
  L.push('');
  L.push('recall@thr = fraction of that mark\'s occurrences for which the model said "punctuation comes next";');
  L.push('AUC-vs-neg = P(score of a positive for that mark > score of a non-punctuation position).');
  L.push('');
  return L.join('\n');
}

module.exports = {
  predictAll, evaluate, pickThreshold, rocAuc, averagePrecision, bce, confusion,
  fitBigramBaseline, formatReport,
};
