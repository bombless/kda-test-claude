# kda-test-claude

用**单层 KDA（Kimi Delta Attention）**在 tinyShakespeare 上做二分类：给定前缀，预测**下一个词元是不是标点符号**。
词表 512，零依赖（纯 Node.js，前向与反向传播全部手写），`npm start` 一条命令跑完整个流程，然后监听 TCP 端口，把**每一个标点符号**的预测性能发给连上来的客户端。

```bash
npm start            # 读数据 → 训练 BPE → 训练 KDA → 评估 → 监听 TCP 7777
nc 127.0.0.1 7777    # 另开一个终端，查看报告
npm test             # 梯度检验 + 多线程梯度一致性检验
```

需要 Node.js ≥ 18，无需 `npm install`。

## 任务

对每个位置 `t`，模型只能看到 `tokens[0..t]`，输出 `P(tokens[t+1] 是标点)`。标签由词表决定：标点词元就是词表里恰好是单个标点字符的那些词元（`! $ & ' , - . : ; ?` 共 10 个）。

数据按字符位置连续切成 90% / 5% / 5%（train / val / test）：

- train：训练 BPE 和模型
- val：挑判决阈值（使 F1 最大），并按验证集 ROC-AUC 保留最佳检查点
- test：只用于最终报告

## 分词器（`src/tokenizer.js`）

512 个词元 = 65 个字符 + 447 次 BPE 合并。类似 GPT-2 先做预分词：带前导空格的字母数字串、连续换行、其他空白、**单个标点**各自成为一个片段，BPE 合并只发生在片段内部。因此标点永远是独立词元，"下一个词元是不是标点"有明确定义，逐标点统计也才有意义。

## 模型（`src/kda.js`）

沿用 Kimi Linear 的 block 设计，但只有 **1 层 KDA**，不加位置编码（NoPE）：

```
x0 = Embedding(token)
x1 = x0 + KDA(RMSNorm(x0))
x2 = x1 + SwiGLU(RMSNorm(x1))
logit_t = w · RMSNorm(x2_t) + b
```

KDA（每个头一个状态 `S ∈ R^{dk×dv}`）：

```
q, k = L2Norm(SiLU(ShortConv(W x)))        v = SiLU(ShortConv(W_v x))
α_t  = exp(-exp(A_h) · softplus(W_fb W_fa x + dt_bias))   # 逐通道（细粒度）衰减，低秩
β_t  = sigmoid(W_β x)
S_t  = (I - β_t k_t k_tᵀ) Diag(α_t) S_{t-1} + β_t k_t v_tᵀ
o_t  = S_tᵀ q_t / sqrt(dk)
out  = W_o ( RMSNorm(o_t) ⊙ sigmoid(W_gb W_ga x) )        # 低秩输出门
```

默认超参：`d_model=64`（潜在空间维度）、4 个头 × 16 维、短卷积核宽 4、门的低秩维度 16、FFN 隐层 128，共 **79,189 个参数**。

与原版 Kimi Linear 的差别（刻意简化）：

- FFN 用稠密 SwiGLU，没有 MoE
- 只有一层，所以没有与 MLA 的混合
- 递推按时间步顺序计算，没有实现分块（chunkwise / WY 表示）的并行算法——对 128 长度的训练窗口足够了

## 训练（`src/train.js`）

AdamW（β=0.9/0.99，权重衰减 0.01，仅作用于矩阵参数），线性 warmup + 余弦衰减，梯度裁剪 1.0。每步 16 个长度 128 的随机窗口，默认 1200 步（约 5.4 个 epoch）。损失是逐位置的二元交叉熵，不做类别重加权。

多个 CPU 核时自动数据并行：参数放在 `SharedArrayBuffer`，每个 worker 线程算一部分窗口的梯度，主线程求和后更新。默认线程数 `min(8, CPU 核数)`。

## 配置（环境变量）

| 变量 | 默认值 | 含义 |
|---|---|---|
| `PORT` | `7777` | 监听端口 |
| `HOST` | `127.0.0.1` | 监听地址（容器里用请设成 `0.0.0.0`） |
| `STEPS` | `1200` | 训练步数 |
| `BATCH` | `16` | 每步窗口数 |
| `SEQ_LEN` | `128` | 窗口长度（词元） |
| `LR` | `3e-3` | 峰值学习率 |
| `WORKERS` | `min(8, 核数)` | 训练线程数，`1` 表示单线程 |
| `SEED` | `1` | 随机种子 |

## 报告里的指标

- **overall**：在验证集选出的阈值下的 accuracy / precision / recall / F1，以及与阈值无关的 ROC-AUC、AP。附带一个只看当前词元的 bigram 基线作为参照（以及"永远预测不是标点"的准确率）。
- **per punctuation mark**：对每个标点 `m`，正例是"下一个词元就是 `m`"的位置，负例是"下一个词元不是任何标点"的位置。
  - `support`：测试集中 `m` 出现的次数
  - `recall@thr`：这些位置中，模型判为"下一个是标点"的比例
  - `mean P`：这些位置上的平均预测概率
  - `AUC-vs-neg`：随机取一个 `m` 的正例和一个负例，正例得分更高的概率

注意模型是二分类，不区分具体是哪个标点，所以逐标点的指标只有召回类的，没有"精确率"。

## 一次完整运行的输出

下面是在 1 核 CPU、单线程、默认配置下的一次真实运行（训练 450 秒；多核机器会快很多）：

```
=== 1-layer KDA punctuation predictor — held-out test report ===
model     : 1 x KDA block (Kimi Delta Attention + SwiGLU), d_model=64, heads=4 x 16, vocab=512, params=79,189
training  : 1200 steps x 16 seqs x 128 tokens, 450s, final train loss 0.1645, checkpoint = step 1050 (best val ROC-AUC)
task      : at each position, is the NEXT token a punctuation mark?  (test: 26,826 positions, 3,001 positive = 11.2%)
threshold : 0.22 (picked on the validation split to maximise F1)

overall
  accuracy 86.8%   precision 43.2%   recall 56.0%   F1 0.487   ROC-AUC 0.868   AP 0.512   BCE 0.2640
  (bigram baseline: P(punct | current token) -> ROC-AUC 0.839, AP 0.412; "always negative" accuracy 88.8%)

per punctuation mark  (positives = positions whose next token is that mark; negatives = next token is NOT punctuation)
  mark  name           support   share   recall@thr   mean P   AUC-vs-neg
  ----  -------------  -------  ------  -----------  -------  ----------
  ","   comma              980   32.7%        57.7%    0.369       0.876
  ":"   colon              637   21.2%        58.9%    0.455       0.885
  "."   period             495   16.5%        61.2%    0.368       0.890
  "'"   apostrophe         307   10.2%        32.9%    0.208       0.784
  ";"   semicolon          177    5.9%        56.5%    0.326       0.865
  "!"   exclamation        160    5.3%        66.9%    0.382       0.888
  "?"   question           137    4.6%        62.0%    0.401       0.890
  "-"   hyphen             108    3.6%        40.7%    0.292       0.767
  "$"   dollar               0    0.0%           -       -           -     (never occurs in the test split)
  "&"   ampersand            0    0.0%           -       -           -     (never occurs in the test split)
```

怎么读这张表：

- 正例只占 11.2%，所以"永远预测不是标点"就能拿到 88.8% 的准确率，**看 accuracy 没有意义**，应看 ROC-AUC / AP / F1。
- 单层 KDA 比只看当前词元的 bigram 基线好一些（AUC 0.868 对 0.839，AP 0.512 对 0.412），但提升有限，训练损失（0.16）与测试损失（0.26）之间有明显差距——这是一个很小的单层模型。
- 句号、感叹号、问号、冒号的 AUC 最高（约 0.885–0.89）；撇号和连字符最低（约 0.77–0.78），召回也最差。可能是因为它们出现在词内部（`I'll`、复合词），不像句末标点那样容易从句子结构上预测，但这只是猜测，没有做消融验证。
- `$` 和 `&` 在测试集里一次也没出现，所以没有指标。

## 测试

```bash
npm test
```

- `test/gradcheck.js`：用中心差分对每个参数核对手写反向传播（Float64，绝对误差 ~1e-9）。
- `test/pool.js`：多线程数据并行算出的梯度与单线程一致。

## 文件

```
src/index.js      入口：整套流程 + 打印报告 + 起 TCP 服务
src/data.js       读取 / 下载 tinyShakespeare，切分 train/val/test
src/tokenizer.js  预分词 + 512 词元 BPE
src/kda.js        单层 KDA 模型（前向 + 反向）
src/train.js      AdamW、训练循环、单线程 / 多线程后端
src/worker.js     数据并行的 worker 线程
src/metrics.js    预测、阈值选择、ROC-AUC / AP、逐标点指标、报告格式化
src/server.js     TCP 服务
data/             tinyShakespeare 原文（公有领域）
```
