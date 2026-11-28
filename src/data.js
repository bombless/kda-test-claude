'use strict';

const fs = require('fs');
const path = require('path');

const DATA_PATH = path.join(__dirname, '..', 'data', 'tinyshakespeare.txt');
const DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt';

/** 读取 tinyShakespeare；仓库里自带一份，万一缺失就现下载 */
async function loadText(log = () => {}) {
  if (!fs.existsSync(DATA_PATH)) {
    log(`本地没有 ${DATA_PATH}，从 ${DATA_URL} 下载…`);
    const res = await fetch(DATA_URL);
    if (!res.ok) throw new Error(`下载失败: HTTP ${res.status}`);
    fs.mkdirSync(path.dirname(DATA_PATH), { recursive: true });
    fs.writeFileSync(DATA_PATH, Buffer.from(await res.arrayBuffer()));
  }
  return fs.readFileSync(DATA_PATH, 'utf8');
}

/** 按字符位置做连续切分：train / val / test */
function splitText(text, valFrac = 0.05, testFrac = 0.05) {
  const n = text.length;
  const a = Math.floor(n * (1 - valFrac - testFrac));
  const b = Math.floor(n * (1 - testFrac));
  return { train: text.slice(0, a), val: text.slice(a, b), test: text.slice(b) };
}

module.exports = { loadText, splitText };
