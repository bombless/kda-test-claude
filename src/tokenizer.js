'use strict';

/**
 * 512 词元的 BPE 分词器。
 *
 * 预分词（类似 GPT-2）：文本先被切成若干"片段"，BPE 合并只在片段内部发生：
 *   - 带可选前导空格的字母/数字串   " the"、"King"
 *   - 连续的换行                    "\n\n"
 *   - 其他空白串
 *   - 单个标点符号                  "," "." "'" ...
 * 因此每个标点符号永远是独立词元，"下一个词元是不是标点"有明确定义。
 */

const PIECE_RE = / ?[\p{L}\p{N}]+|[^\S\n]+|\n+|[^\p{L}\p{N}\s]/gu;
const PUNCT_RE = /^[^\p{L}\p{N}\s]$/u;

const PUNCT_NAMES = {
  ',': 'comma', '.': 'period', ';': 'semicolon', ':': 'colon', '!': 'exclamation',
  '?': 'question', "'": 'apostrophe', '-': 'hyphen', '"': 'double-quote',
  '(': 'lparen', ')': 'rparen', '&': 'ampersand', '$': 'dollar', '[': 'lbracket',
  ']': 'rbracket', '/': 'slash', '*': 'asterisk', '_': 'underscore',
};

function pieces(text) {
  return text.match(PIECE_RE) || [];
}

class BPETokenizer {
  /**
   * @param {string[]} vocab  id -> 字符串
   * @param {Array<[number, number]>} merges  按优先级排序的合并规则（以 id 表示）
   */
  constructor(vocab, merges) {
    this.vocab = vocab;
    this.merges = merges;
    this.charToId = new Map();
    vocab.forEach((s, id) => { if ([...s].length === 1) this.charToId.set(s, id); });
    this.rank = new Map();
    merges.forEach(([a, b], r) => this.rank.set(a * 65536 + b, r));
    this.mergedId = merges.map((_, r) => this.vocab.length - merges.length + r);
    this.cache = new Map();
    this.isPunct = new Uint8Array(vocab.length);
    vocab.forEach((s, id) => { this.isPunct[id] = PUNCT_RE.test(s) ? 1 : 0; });
  }

  get size() { return this.vocab.length; }

  /** 在 trainText 上学习合并规则；字母表取自 alphabetText（整份语料的字符集）。 */
  static train(trainText, alphabetText, vocabSize) {
    const alphabet = [...new Set(alphabetText)].sort();
    const vocab = alphabet.slice();
    const charToId = new Map(vocab.map((s, i) => [s, i]));

    // 统计唯一片段的频次，只对长度 >= 2 的片段做 BPE
    const freq = new Map();
    for (const p of pieces(trainText)) freq.set(p, (freq.get(p) || 0) + 1);
    const words = [];
    for (const [p, n] of freq) {
      const chars = [...p];
      if (chars.length >= 2) words.push({ syms: chars.map((c) => charToId.get(c)), n });
    }

    const merges = [];
    while (vocab.length < vocabSize) {
      const counts = new Map();
      for (const w of words) {
        const s = w.syms;
        for (let i = 0; i + 1 < s.length; i++) {
          const key = s[i] * 65536 + s[i + 1];
          counts.set(key, (counts.get(key) || 0) + w.n);
        }
      }
      let best = -1, bestN = 0;
      for (const [key, n] of counts) {
        if (n > bestN || (n === bestN && key < best)) { best = key; bestN = n; }
      }
      if (best < 0) break; // 没有可合并的了
      const a = Math.floor(best / 65536), b = best % 65536;
      const id = vocab.length;
      vocab.push(vocab[a] + vocab[b]);
      merges.push([a, b]);
      for (const w of words) {
        const s = w.syms;
        if (s.length < 2) continue;
        const out = [];
        for (let i = 0; i < s.length; i++) {
          if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { out.push(id); i++; } else out.push(s[i]);
        }
        w.syms = out;
      }
    }
    return new BPETokenizer(vocab, merges);
  }

  _encodePiece(p) {
    const hit = this.cache.get(p);
    if (hit) return hit;
    let syms = [...p].map((c) => {
      const id = this.charToId.get(c);
      if (id === undefined) throw new Error(`字符 ${JSON.stringify(c)} 不在字母表里`);
      return id;
    });
    for (;;) {
      let bestRank = Infinity, bestAt = -1;
      for (let i = 0; i + 1 < syms.length; i++) {
        const r = this.rank.get(syms[i] * 65536 + syms[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; bestAt = i; }
      }
      if (bestAt < 0) break;
      const [a, b] = this.merges[bestRank];
      const id = this.mergedId[bestRank];
      const out = [];
      for (let i = 0; i < syms.length; i++) {
        if (i + 1 < syms.length && syms[i] === a && syms[i + 1] === b) { out.push(id); i++; } else out.push(syms[i]);
      }
      syms = out;
    }
    this.cache.set(p, syms);
    return syms;
  }

  encode(text) {
    const ids = [];
    for (const p of pieces(text)) for (const id of this._encodePiece(p)) ids.push(id);
    return Int32Array.from(ids);
  }

  decode(ids) {
    let s = '';
    for (const id of ids) s += this.vocab[id];
    return s;
  }

  /** 词表中所有标点符号词元的 id */
  punctIds() {
    const out = [];
    for (let id = 0; id < this.vocab.length; id++) if (this.isPunct[id]) out.push(id);
    return out;
  }

  static punctName(ch) {
    return PUNCT_NAMES[ch] || `U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}`;
  }
}

module.exports = { BPETokenizer, pieces };
