'use strict';

/**
 * 单层 KDA（Kimi Delta Attention）二分类模型。零依赖，前向/反向全部手写。
 *
 * 结构（沿用 Kimi Linear 的 block 设计，但只有 1 层，且没有 MLA 层）：
 *
 *   x0 = Embedding(token)                         // NoPE：不加位置编码
 *   x1 = x0 + KDA(RMSNorm(x0))
 *   x2 = x1 + SwiGLU(RMSNorm(x1))                 // 原版是 MoE，这里用稠密 FFN
 *   logit_t = w · RMSNorm(x2_t) + b               // 预测"第 t+1 个词元是不是标点"
 *
 * KDA（每个头独立，状态 S ∈ R^{dk×dv}）：
 *   q, k = L2Norm(SiLU(ShortConv(W x)))
 *   v    = SiLU(ShortConv(W_v x))
 *   α_t  = exp(-exp(A_h) · softplus(W_fb W_fa x + dt_bias))   // 逐通道（细粒度）衰减，作用在 key 维
 *   β_t  = sigmoid(W_β x)
 *   S_t  = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
 *   o_t  = S_tᵀ q_t / sqrt(dk)
 *   out  = W_o ( RMSNorm(o_t) ⊙ sigmoid(W_gb W_ga x) )        // 低秩输出门
 *
 * 为了便于逐元素做梯度检验，全程使用 Float64Array。
 */

const EPS = 1e-6;

const DEFAULT_CONFIG = {
  vocab: 512,
  dModel: 64,      // 潜在空间（残差流）维度
  heads: 4,
  headDim: 16,     // dk = dv
  convSize: 4,     // 短卷积核宽
  gateRank: 16,    // 衰减门 / 输出门的低秩维度（Kimi Linear 取 = headDim）
  ffnHidden: 128,
  maxLen: 128,
};

// ---------------------------------------------------------------- 随机数

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussian(rng) {
  const u = 1 - rng(), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------- 数值小工具

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));

// ---------------------------------------------------------------- 算子（前向 + 反向）
// 所有反向函数都是"累加"到 d* 上（+=），调用前由调用者清零。

/**
 * Y[t,o] = Σ_i X[t,i] · W[o,i]
 * 一次算 4 个输出通道：共享对 X 的读取，并且有 4 条相互独立的累加链（否则受浮点加法延迟限制）。
 */
function linearFwd(X, W, Y, T, nin, nout) {
  const o4 = nout - (nout % 4);
  for (let t = 0; t < T; t++) {
    const xo = t * nin, yo = t * nout;
    let o = 0;
    for (; o < o4; o += 4) {
      const w0 = o * nin, w1 = w0 + nin, w2 = w1 + nin, w3 = w2 + nin;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < nin; i++) {
        const x = X[xo + i];
        s0 += x * W[w0 + i]; s1 += x * W[w1 + i]; s2 += x * W[w2 + i]; s3 += x * W[w3 + i];
      }
      Y[yo + o] = s0; Y[yo + o + 1] = s1; Y[yo + o + 2] = s2; Y[yo + o + 3] = s3;
    }
    for (; o < nout; o++) {
      const wo = o * nin;
      let s = 0;
      for (let i = 0; i < nin; i++) s += X[xo + i] * W[wo + i];
      Y[yo + o] = s;
    }
  }
}

/**
 * dX[t,i] += Σ_o dY[t,o] · W[o,i]      （按 4 个 o 一组）
 * dW[o,i] += Σ_t dY[t,o] · X[t,i]      （按 4 个 t 一组）
 */
function linearBwd(X, W, dY, dX, dW, T, nin, nout) {
  const o4 = nout - (nout % 4);
  for (let t = 0; t < T; t++) {
    const xo = t * nin, yo = t * nout;
    let o = 0;
    for (; o < o4; o += 4) {
      const g0 = dY[yo + o], g1 = dY[yo + o + 1], g2 = dY[yo + o + 2], g3 = dY[yo + o + 3];
      const w0 = o * nin, w1 = w0 + nin, w2 = w1 + nin, w3 = w2 + nin;
      for (let i = 0; i < nin; i++) dX[xo + i] += g0 * W[w0 + i] + g1 * W[w1 + i] + g2 * W[w2 + i] + g3 * W[w3 + i];
    }
    for (; o < nout; o++) {
      const g = dY[yo + o], wo = o * nin;
      for (let i = 0; i < nin; i++) dX[xo + i] += g * W[wo + i];
    }
  }
  const t4 = T - (T % 4);
  for (let o = 0; o < nout; o++) {
    const wo = o * nin;
    let t = 0;
    for (; t < t4; t += 4) {
      const g0 = dY[t * nout + o], g1 = dY[(t + 1) * nout + o], g2 = dY[(t + 2) * nout + o], g3 = dY[(t + 3) * nout + o];
      const x0 = t * nin, x1 = x0 + nin, x2 = x1 + nin, x3 = x2 + nin;
      for (let i = 0; i < nin; i++) dW[wo + i] += g0 * X[x0 + i] + g1 * X[x1 + i] + g2 * X[x2 + i] + g3 * X[x3 + i];
    }
    for (; t < T; t++) {
      const g = dY[t * nout + o], xo = t * nin;
      for (let i = 0; i < nin; i++) dW[wo + i] += g * X[xo + i];
    }
  }
}

/** y = x · r · w, r = 1/sqrt(mean(x²)+eps)，对每一行（长度 dim）独立做 */
function rmsnormFwd(X, w, Y, R, rows, dim) {
  for (let r = 0; r < rows; r++) {
    const o = r * dim;
    let s = 0;
    for (let i = 0; i < dim; i++) s += X[o + i] * X[o + i];
    const inv = 1 / Math.sqrt(s / dim + EPS);
    R[r] = inv;
    for (let i = 0; i < dim; i++) Y[o + i] = X[o + i] * inv * w[i];
  }
}
function rmsnormBwd(X, w, R, dY, dX, dw, rows, dim) {
  for (let r = 0; r < rows; r++) {
    const o = r * dim, inv = R[r];
    let dot = 0;
    for (let i = 0; i < dim; i++) {
      dot += dY[o + i] * w[i] * X[o + i];
      dw[i] += dY[o + i] * X[o + i] * inv;
    }
    const c = (inv * inv * inv * dot) / dim;
    for (let i = 0; i < dim; i++) dX[o + i] += inv * dY[o + i] * w[i] - c * X[o + i];
  }
}

/** y = x / sqrt(Σx²+eps)，每行独立 */
function l2normFwd(X, Y, INV, rows, dim) {
  for (let r = 0; r < rows; r++) {
    const o = r * dim;
    let s = 0;
    for (let i = 0; i < dim; i++) s += X[o + i] * X[o + i];
    const inv = 1 / Math.sqrt(s + EPS);
    INV[r] = inv;
    for (let i = 0; i < dim; i++) Y[o + i] = X[o + i] * inv;
  }
}
function l2normBwd(Y, INV, dY, dX, rows, dim) {
  for (let r = 0; r < rows; r++) {
    const o = r * dim;
    let dot = 0;
    for (let i = 0; i < dim; i++) dot += dY[o + i] * Y[o + i];
    for (let i = 0; i < dim; i++) dX[o + i] += INV[r] * (dY[o + i] - Y[o + i] * dot);
  }
}

/**
 * 深度可分离因果短卷积 + SiLU。W 的布局是 [K, C]（w[j*C + c]），W[(K-1)*C + c] 对应当前时刻。
 * Z = conv(U)，A = silu(Z)
 */
function convSiluFwd(U, W, Z, A, T, C, K) {
  for (let t = 0; t < T; t++) {
    const zo = t * C;
    for (let c = 0; c < C; c++) Z[zo + c] = 0;
    for (let j = 0; j < K; j++) {
      const s = t - (K - 1) + j;
      if (s < 0) continue;
      const uo = s * C, wo = j * C;
      for (let c = 0; c < C; c++) Z[zo + c] += W[wo + c] * U[uo + c];
    }
    for (let c = 0; c < C; c++) {
      const z = Z[zo + c];
      A[zo + c] = z * sigmoid(z);
    }
  }
}
function convSiluBwd(U, W, Z, dA, dU, dW, T, C, K, dZbuf) {
  for (let t = 0; t < T; t++) {
    const zo = t * C;
    for (let c = 0; c < C; c++) {
      const z = Z[zo + c], sg = sigmoid(z);
      dZbuf[c] = dA[zo + c] * sg * (1 + z * (1 - sg));
    }
    for (let j = 0; j < K; j++) {
      const s = t - (K - 1) + j;
      if (s < 0) continue;
      const uo = s * C, wo = j * C;
      for (let c = 0; c < C; c++) {
        dU[uo + c] += dZbuf[c] * W[wo + c];
        dW[wo + c] += dZbuf[c] * U[uo + c];
      }
    }
  }
}

// ---------------------------------------------------------------- 参数表

function buildSpecs(c) {
  const D = c.dModel, A = c.heads * c.headDim, H = c.heads, dh = c.headDim;
  const R = c.gateRank, K = c.convSize, Hf = c.ffnHidden, V = c.vocab;
  const lin = (nin) => ({ kind: 'normal', std: 1 / Math.sqrt(nin) });
  return [
    { name: 'emb', size: V * D, init: { kind: 'normal', std: 0.3 }, decay: true },
    { name: 'ln1', size: D, init: { kind: 'const', v: 1 } },
    { name: 'wq', size: A * D, init: lin(D), decay: true },
    { name: 'wk', size: A * D, init: lin(D), decay: true },
    { name: 'wv', size: A * D, init: lin(D), decay: true },
    { name: 'cq', size: K * A, init: { kind: 'uniform', a: 1 / Math.sqrt(K) }, decay: true },
    { name: 'ck', size: K * A, init: { kind: 'uniform', a: 1 / Math.sqrt(K) }, decay: true },
    { name: 'cv', size: K * A, init: { kind: 'uniform', a: 1 / Math.sqrt(K) }, decay: true },
    { name: 'wbeta', size: H * D, init: lin(D), decay: true },
    { name: 'wfa', size: R * D, init: lin(D), decay: true },
    { name: 'wfb', size: A * R, init: { kind: 'normal', std: 0.02 }, decay: true },
    { name: 'dtbias', size: A, init: { kind: 'dtbias' } },
    { name: 'alog', size: H, init: { kind: 'alog' } },
    { name: 'wga', size: R * D, init: lin(D), decay: true },
    { name: 'wgb', size: A * R, init: lin(R), decay: true },
    { name: 'onorm', size: dh, init: { kind: 'const', v: 1 } },
    { name: 'wo', size: D * A, init: lin(A), decay: true },
    { name: 'ln2', size: D, init: { kind: 'const', v: 1 } },
    { name: 'wff1', size: Hf * D, init: lin(D), decay: true },
    { name: 'wff3', size: Hf * D, init: lin(D), decay: true },
    { name: 'wff2', size: D * Hf, init: lin(Hf), decay: true },
    { name: 'lnf', size: D, init: { kind: 'const', v: 1 } },
    { name: 'whead', size: D, init: lin(D), decay: true },
    { name: 'bhead', size: 1, init: { kind: 'const', v: 0 } },
  ];
}

// ---------------------------------------------------------------- 模型

class KDAModel {
  /**
   * @param {object} cfg
   * @param {{params?: Float64Array, grads?: Float64Array}} [opts]  可传入共享内存上的缓冲区（多线程训练用）
   */
  constructor(cfg = {}, opts = {}) {
    const c = (this.cfg = Object.assign({}, DEFAULT_CONFIG, cfg));
    c.dAttn = c.heads * c.headDim;
    this.specs = buildSpecs(c);
    let total = 0;
    for (const s of this.specs) { s.offset = total; total += s.size; }
    this.nParams = total;
    this.params = opts.params || new Float64Array(total);
    this.grads = opts.grads || new Float64Array(total);
    this.p = {};
    this.g = {};
    for (const s of this.specs) {
      this.p[s.name] = this.params.subarray(s.offset, s.offset + s.size);
      this.g[s.name] = this.grads.subarray(s.offset, s.offset + s.size);
    }
    this._alloc();
  }

  init(seed = 1) {
    const rng = mulberry32(seed);
    for (const s of this.specs) {
      const v = this.p[s.name], k = s.init;
      for (let i = 0; i < v.length; i++) {
        switch (k.kind) {
          case 'normal': v[i] = k.std * gaussian(rng); break;
          case 'uniform': v[i] = (2 * rng() - 1) * k.a; break;
          case 'const': v[i] = k.v; break;
          case 'dtbias': { // dt ∈ [1e-3, 1e-1]（对数均匀），存 softplus 的反函数
            const dt = Math.exp(Math.log(1e-3) + rng() * (Math.log(1e-1) - Math.log(1e-3)));
            v[i] = dt + Math.log(-Math.expm1(-dt));
            break;
          }
          case 'alog': v[i] = Math.log(1 + 15 * rng()); break; // A ∈ [1, 16]
          default: throw new Error('unknown init ' + k.kind);
        }
      }
    }
    return this;
  }

  /** 把分类头的偏置设成先验 logit，收敛更快 */
  setPrior(p) {
    this.p.bhead[0] = Math.log(p / (1 - p));
  }

  _alloc() {
    const c = this.cfg, T = c.maxLen, D = c.dModel, A = c.dAttn, H = c.heads, dh = c.headDim;
    const R = c.gateRank, Hf = c.ffnHidden;
    const f = (n) => new Float64Array(n);
    this.w = {
      x0: f(T * D), h1: f(T * D), r1: f(T),
      qraw: f(T * A), kraw: f(T * A), vraw: f(T * A),
      qz: f(T * A), kz: f(T * A), vz: f(T * A),
      qa: f(T * A), ka: f(T * A), va: f(T * A),
      qn: f(T * A), kn: f(T * A), qinv: f(T * H), kinv: f(T * H),
      betaz: f(T * H), beta: f(T * H),
      fa: f(T * R), fz: f(T * A), alpha: f(T * A),
      S: f((T + 1) * H * dh * dh), rv: f(T * A),
      o: f(T * A), on: f(T * A), ro: f(T * H),
      ga: f(T * R), gz: f(T * A), gs: f(T * A), oh: f(T * A),
      att: f(T * D), x1: f(T * D), h2: f(T * D), r2: f(T),
      a1: f(T * Hf), a3: f(T * Hf), act: f(T * Hf), ffn: f(T * D),
      x2: f(T * D), hf: f(T * D), rf: f(T),
      logits: f(T),
    };
    // 反向缓冲
    this.d = {
      x0: f(T * D), h1: f(T * D), x1: f(T * D), h2: f(T * D), x2: f(T * D), hf: f(T * D),
      ffn: f(T * D), act: f(T * Hf), a1: f(T * Hf), a3: f(T * Hf),
      att: f(T * D), oh: f(T * A), on: f(T * A), gs: f(T * A), gz: f(T * A), ga: f(T * R),
      o: f(T * A),
      qn: f(T * A), kn: f(T * A), qa: f(T * A), ka: f(T * A), va: f(T * A),
      qraw: f(T * A), kraw: f(T * A), vraw: f(T * A),
      betaz: f(T * H), beta: f(T * H),
      alpha: f(T * A), fz: f(T * A), fa: f(T * R),
      logit: f(T),
    };
    this.tmp = {
      dZ: f(A),
      dS: f(dh * dh),
      dq: f(dh), dk: f(dh), dv: f(dh), dal: f(dh), du: f(dh), dr: f(dh), r: f(dh), u: f(dh),
    };
  }

  /** 前向。tok: Int32Array（长度 >= T），结果在 this.w.logits[0..T) */
  forward(tok, T) {
    const c = this.cfg, p = this.p, w = this.w;
    const D = c.dModel, A = c.dAttn, H = c.heads, dh = c.headDim, R = c.gateRank, K = c.convSize, Hf = c.ffnHidden;
    if (T > c.maxLen) throw new Error(`序列长度 ${T} 超过 maxLen=${c.maxLen}`);

    // 1) 嵌入 + 预归一化
    for (let t = 0; t < T; t++) {
      const e = tok[t] * D, o = t * D;
      for (let i = 0; i < D; i++) w.x0[o + i] = p.emb[e + i];
    }
    rmsnormFwd(w.x0, p.ln1, w.h1, w.r1, T, D);

    // 2) q/k/v：线性 → 短卷积 → SiLU
    linearFwd(w.h1, p.wq, w.qraw, T, D, A);
    linearFwd(w.h1, p.wk, w.kraw, T, D, A);
    linearFwd(w.h1, p.wv, w.vraw, T, D, A);
    convSiluFwd(w.qraw, p.cq, w.qz, w.qa, T, A, K);
    convSiluFwd(w.kraw, p.ck, w.kz, w.ka, T, A, K);
    convSiluFwd(w.vraw, p.cv, w.vz, w.va, T, A, K);
    l2normFwd(w.qa, w.qn, w.qinv, T * H, dh);
    l2normFwd(w.ka, w.kn, w.kinv, T * H, dh);

    // 3) β 门
    linearFwd(w.h1, p.wbeta, w.betaz, T, D, H);
    for (let i = 0; i < T * H; i++) w.beta[i] = sigmoid(w.betaz[i]);

    // 4) 细粒度衰减门 α（逐通道）
    linearFwd(w.h1, p.wfa, w.fa, T, D, R);
    linearFwd(w.fa, p.wfb, w.fz, T, R, A);
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const ea = Math.exp(p.alog[h]);
        for (let i = 0; i < dh; i++) {
          const idx = t * A + h * dh + i;
          w.fz[idx] += p.dtbias[h * dh + i];
          w.alpha[idx] = Math.exp(-ea * softplus(w.fz[idx]));
        }
      }
    }

    // 5) delta 规则递推（逐头、逐时间步）
    const hs = dh * dh, scale = 1 / Math.sqrt(dh), S = w.S;
    S.fill(0, 0, H * hs); // S_0 = 0
    const r = this.tmp.r;
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const prev = (t * H + h) * hs, next = ((t + 1) * H + h) * hs;
        const vo = t * A + h * dh;
        const b = w.beta[t * H + h];
        r.fill(0);
        for (let i = 0; i < dh; i++) {
          const kal = w.kn[vo + i] * w.alpha[vo + i];
          const row = prev + i * dh;
          for (let j = 0; j < dh; j++) r[j] += kal * S[row + j];
        }
        for (let j = 0; j < dh; j++) w.rv[vo + j] = r[j];
        for (let j = 0; j < dh; j++) w.o[vo + j] = 0;
        for (let i = 0; i < dh; i++) {
          const al = w.alpha[vo + i], ki = w.kn[vo + i], qi = w.qn[vo + i];
          const rp = prev + i * dh, rn = next + i * dh;
          for (let j = 0; j < dh; j++) {
            const sn = al * S[rp + j] + ki * b * (w.va[vo + j] - r[j]);
            S[rn + j] = sn;
            w.o[vo + j] += qi * sn;
          }
        }
        for (let j = 0; j < dh; j++) w.o[vo + j] *= scale;
      }
    }

    // 6) 每头 RMSNorm × 低秩输出门 → W_o
    rmsnormFwd(w.o, p.onorm, w.on, w.ro, T * H, dh);
    linearFwd(w.h1, p.wga, w.ga, T, D, R);
    linearFwd(w.ga, p.wgb, w.gz, T, R, A);
    for (let i = 0; i < T * A; i++) {
      w.gs[i] = sigmoid(w.gz[i]);
      w.oh[i] = w.on[i] * w.gs[i];
    }
    linearFwd(w.oh, p.wo, w.att, T, A, D);
    for (let i = 0; i < T * D; i++) w.x1[i] = w.x0[i] + w.att[i];

    // 7) SwiGLU FFN
    rmsnormFwd(w.x1, p.ln2, w.h2, w.r2, T, D);
    linearFwd(w.h2, p.wff1, w.a1, T, D, Hf);
    linearFwd(w.h2, p.wff3, w.a3, T, D, Hf);
    for (let i = 0; i < T * Hf; i++) w.act[i] = w.a1[i] * sigmoid(w.a1[i]) * w.a3[i];
    linearFwd(w.act, p.wff2, w.ffn, T, Hf, D);
    for (let i = 0; i < T * D; i++) w.x2[i] = w.x1[i] + w.ffn[i];

    // 8) 分类头
    rmsnormFwd(w.x2, p.lnf, w.hf, w.rf, T, D);
    for (let t = 0; t < T; t++) {
      let s = p.bhead[0];
      const o = t * D;
      for (let i = 0; i < D; i++) s += w.hf[o + i] * p.whead[i];
      w.logits[t] = s;
    }
    return w.logits;
  }

  /** 预测概率 P(下一个词元是标点)，写入 out[0..T) */
  predict(tok, T, out) {
    this.forward(tok, T);
    for (let t = 0; t < T; t++) out[t] = sigmoid(this.w.logits[t]);
    return out;
  }

  /**
   * 前向 + 反向。labels[t] ∈ {0,1}。梯度累加到 this.grads（调用者负责清零），
   * 每个位置的梯度乘以 gradScale。返回 BCE 损失之和（未平均）。
   */
  lossAndGrad(tok, labels, T, gradScale = 1) {
    this.forward(tok, T);
    const c = this.cfg, p = this.p, g = this.g, w = this.w, d = this.d, tmp = this.tmp;
    const D = c.dModel, A = c.dAttn, H = c.heads, dh = c.headDim, R = c.gateRank, K = c.convSize, Hf = c.ffnHidden;
    for (const k of Object.keys(d)) d[k].fill(0, 0, k === 'logit' ? T : undefined);

    // ---- 损失
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const z = w.logits[t], y = labels[t];
      loss += Math.max(z, 0) - y * z + Math.log1p(Math.exp(-Math.abs(z)));
      d.logit[t] = (sigmoid(z) - y) * gradScale;
    }

    // ---- 分类头
    for (let t = 0; t < T; t++) {
      const o = t * D, dl = d.logit[t];
      g.bhead[0] += dl;
      for (let i = 0; i < D; i++) {
        g.whead[i] += dl * w.hf[o + i];
        d.hf[o + i] += dl * p.whead[i];
      }
    }
    rmsnormBwd(w.x2, p.lnf, w.rf, d.hf, d.x2, g.lnf, T, D);

    // ---- x2 = x1 + ffn
    for (let i = 0; i < T * D; i++) { d.x1[i] += d.x2[i]; d.ffn[i] += d.x2[i]; }
    linearBwd(w.act, p.wff2, d.ffn, d.act, g.wff2, T, Hf, D);
    for (let i = 0; i < T * Hf; i++) {
      const a1 = w.a1[i], sg = sigmoid(a1), silu = a1 * sg;
      d.a1[i] = d.act[i] * w.a3[i] * sg * (1 + a1 * (1 - sg));
      d.a3[i] = d.act[i] * silu;
    }
    linearBwd(w.h2, p.wff1, d.a1, d.h2, g.wff1, T, D, Hf);
    linearBwd(w.h2, p.wff3, d.a3, d.h2, g.wff3, T, D, Hf);
    rmsnormBwd(w.x1, p.ln2, w.r2, d.h2, d.x1, g.ln2, T, D);

    // ---- x1 = x0 + att
    for (let i = 0; i < T * D; i++) { d.x0[i] += d.x1[i]; d.att[i] += d.x1[i]; }
    linearBwd(w.oh, p.wo, d.att, d.oh, g.wo, T, A, D);

    // ---- oh = on ⊙ gs
    for (let i = 0; i < T * A; i++) {
      d.on[i] = d.oh[i] * w.gs[i];
      d.gz[i] = d.oh[i] * w.on[i] * w.gs[i] * (1 - w.gs[i]);
    }
    linearBwd(w.ga, p.wgb, d.gz, d.ga, g.wgb, T, R, A);
    linearBwd(w.h1, p.wga, d.ga, d.h1, g.wga, T, D, R);
    rmsnormBwd(w.o, p.onorm, w.ro, d.on, d.o, g.onorm, T * H, dh);

    // ---- delta 规则递推的反向（时间倒序）
    const hs = dh * dh, scale = 1 / Math.sqrt(dh), S = w.S;
    const { dS, dq, dk, du, dr, dal } = tmp;
    for (let h = 0; h < H; h++) {
      dS.fill(0);
      for (let t = T - 1; t >= 0; t--) {
        const prev = (t * H + h) * hs, next = ((t + 1) * H + h) * hs;
        const vo = t * A + h * dh;
        const b = w.beta[t * H + h];
        dq.fill(0); dk.fill(0); du.fill(0); dr.fill(0); dal.fill(0);

        // o_j = scale · Σ_i q_i S_t[i][j]
        for (let i = 0; i < dh; i++) {
          const qi = w.qn[vo + i], rn = next + i * dh, ri = i * dh;
          let s = 0;
          for (let j = 0; j < dh; j++) {
            const go = d.o[vo + j];
            s += go * S[rn + j];
            dS[ri + j] += scale * qi * go;
          }
          dq[i] = scale * s;
        }
        // S_t = S' + k uᵀ,  u = β (v - r)
        for (let i = 0; i < dh; i++) {
          const ki = w.kn[vo + i], ri = i * dh;
          let s = 0;
          for (let j = 0; j < dh; j++) {
            const u = b * (w.va[vo + j] - w.rv[vo + j]);
            du[j] += ki * dS[ri + j];
            s += dS[ri + j] * u;
          }
          dk[i] = s;
        }
        let db = 0;
        for (let j = 0; j < dh; j++) {
          const diff = w.va[vo + j] - w.rv[vo + j];
          db += du[j] * diff;
          d.va[vo + j] += b * du[j];
          dr[j] = -b * du[j];
        }
        // r_j = Σ_i k_i S'_ij,  S'_ij = α_i S_{t-1}[i][j]
        for (let i = 0; i < dh; i++) {
          const ki = w.kn[vo + i], al = w.alpha[vo + i], pi = prev + i * dh, ri = i * dh;
          let sk = 0, sa = 0;
          for (let j = 0; j < dh; j++) {
            const sp = S[pi + j];
            sk += dr[j] * al * sp;
            const dSp = dS[ri + j] + ki * dr[j];
            sa += dSp * sp;
            dS[ri + j] = al * dSp; // 现在是对 S_{t-1} 的梯度
          }
          dk[i] += sk;
          dal[i] = sa;
        }
        for (let i = 0; i < dh; i++) {
          d.qn[vo + i] += dq[i];
          d.kn[vo + i] += dk[i];
          d.alpha[vo + i] += dal[i];
        }
        d.beta[t * H + h] += db;
      }
    }

    // ---- α 的反向：α = exp(g),  g = -exp(A_h)·softplus(z)
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        const ea = Math.exp(p.alog[h]);
        for (let i = 0; i < dh; i++) {
          const idx = t * A + h * dh + i;
          const z = w.fz[idx], sp = softplus(z);
          const dgv = d.alpha[idx] * w.alpha[idx];       // dL/dg
          g.alog[h] += dgv * (-ea * sp);                  // dg/dA_log = -exp(A)·softplus(z)
          const dz = dgv * (-ea) * sigmoid(z);
          d.fz[idx] += dz;
          g.dtbias[h * dh + i] += dz;
        }
      }
    }
    linearBwd(w.fa, p.wfb, d.fz, d.fa, g.wfb, T, R, A);
    linearBwd(w.h1, p.wfa, d.fa, d.h1, g.wfa, T, D, R);

    // ---- β 的反向
    for (let i = 0; i < T * H; i++) d.betaz[i] = d.beta[i] * w.beta[i] * (1 - w.beta[i]);
    linearBwd(w.h1, p.wbeta, d.betaz, d.h1, g.wbeta, T, D, H);

    // ---- q/k 的 L2 归一化、短卷积、线性层
    l2normBwd(w.qn, w.qinv, d.qn, d.qa, T * H, dh);
    l2normBwd(w.kn, w.kinv, d.kn, d.ka, T * H, dh);
    convSiluBwd(w.qraw, p.cq, w.qz, d.qa, d.qraw, g.cq, T, A, K, tmp.dZ);
    convSiluBwd(w.kraw, p.ck, w.kz, d.ka, d.kraw, g.ck, T, A, K, tmp.dZ);
    convSiluBwd(w.vraw, p.cv, w.vz, d.va, d.vraw, g.cv, T, A, K, tmp.dZ);
    linearBwd(w.h1, p.wq, d.qraw, d.h1, g.wq, T, D, A);
    linearBwd(w.h1, p.wk, d.kraw, d.h1, g.wk, T, D, A);
    linearBwd(w.h1, p.wv, d.vraw, d.h1, g.wv, T, D, A);

    // ---- 预归一化 + 嵌入
    rmsnormBwd(w.x0, p.ln1, w.r1, d.h1, d.x0, g.ln1, T, D);
    for (let t = 0; t < T; t++) {
      const e = tok[t] * D, o = t * D;
      for (let i = 0; i < D; i++) g.emb[e + i] += d.x0[o + i];
    }
    return loss;
  }
}

module.exports = { KDAModel, DEFAULT_CONFIG, sigmoid, mulberry32 };
