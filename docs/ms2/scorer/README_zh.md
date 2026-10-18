# M2.9 互动度打分模型（engagement scorer）— 临时同步目录

> **这个目录是临时的。** 它只负责把代码从本地推到 GitHub，方便在 GCP 上 sync 下来跑。
> 最终形态应当并回 `src/scorer/`，改用 `src/shared/` 的 io/config/manifest（见第 7 节），
> 再做 Docker 化。**不要在这里长期开发，也不要让它和 `src/shared/` 的 helper 长期并存两份。**
>
> 除本目录外，本次推送**没有改动仓库里任何其他文件**。

---

## 1. 这个组件是什么

给定一段脚本文本，输出一个 `[0,1]` 的标量分数，用来给候选脚本**排序**。

下游三个用途：
1. **M2.8** 构造 DPO 偏好对时，用它切分 chosen / rejected
2. **M3.4** 作为离线评估指标，对比 zero-shot / SFT / DPO
3. **M2.13 / M3.8** 前端给每个候选 variant 显示分数

关键前提：**下游全都只要序关系，不要校准过的数值**。没有任何一环消费"预测出的互动率"本身。
这一点决定了后面大部分设计。

---

## 2. 怎么跑

```bash
# 依赖
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn pyarrow joblib pyyaml pytest ruff

# 指向 preprocess 的产物（默认读 ./data，仓库根目录的话用 ../data）
export DATA_ROOT=../data

# 1) 先看 parquet 的真实 schema，确认列名对得上
.venv/bin/python scorer/train_scorer.py --inspect

# 2) EB 平滑诊断（第 4 节的证据，可复现）
.venv/bin/python scorer/train_scorer.py --eb-diagnostic

# 3) 完整训练 + 评估
.venv/bin/python scorer/train_scorer.py

# 快速冒烟
SAMPLE_N=2000 .venv/bin/python scorer/train_scorer.py --no-bootstrap

# 4) 推理（Script JSON → 分数）
.venv/bin/python scorer/score.py --demo
.venv/bin/python scorer/score.py --demo --optimize-for shares

# 测试
.venv/bin/python -m pytest tests -q        # 33 passed
```

**输入**：`$DATA_ROOT/processed/v1/videos.parquet`（M2.6 preprocess 的产物）
**输出**：`$DATA_ROOT/scorer/v1/{model.joblib, metrics.json, manifest.json}`

`results/` 里存着本次跑出来的 `metrics.json`、`manifest.json`、训练日志和 EB 诊断输出，可以直接看。

---

## 3. 具体做了什么

### 3.1 任务形式

```
text → TF-IDF(1-2gram) → Ridge(多输出) → 3 个 log-rate 预测
                                            ↓ 训练集分位数表归一化
                                      3 个百分位 → w·pct → 单标量 score
```

- **目标**：`likes_log_rate` / `comments_log_rate` / `shares_log_rate`，即 `log10((count+1)/views)`
- **估计量**：多输出岭回归，α=1。Frobenius 范数在列上可分离，所以这**严格等价于三个共享设计矩阵的独立岭回归**，
  写成一次调用只是为了序列化成一个对象。真正的多任务共享要等 v2 的共享编码器。
- **设计矩阵**：8,428 × 25,215 稀疏，密度 0.37%，**p/n = 2.99（p > n）**。
  正则化在这里不是精调手段，而是让估计量有定义的前提；**单个系数不可解释为效应**。

### 3.2 训练/评估总体：只用有 transcript 的 10,337 行

preprocess 的 `text` 列是四段拼接：`[CAPTION] / [HASHTAGS] / [ON-SCREEN] / [TRANSCRIPT]`。

**caption 不是字幕**，是发帖时写在视频下方的文案。而**生成出来的脚本没有 caption**，
所以 scorer 必须在无 caption 的文本上工作。

问题在于：在全部 34,525 行上去掉 caption 后，**词数中位数只剩 2 词**，55.7% 的行 ≤3 词
（无 transcript 的行里更是 79.4%）。对多数视频而言 caption 就是全部文本。
在这种行上训练和评估，度量的是一个部署中永远不会遇到的总体。

因此限制到**带 transcript 的 10,337 行（29.9%）**。该子集上去掉 caption 后中位 61 词，
与一份生成脚本的长度相当。实测效果：shares 的博主内 pairwise accuracy 从 0.529 → 0.640。

> 注意：这正是团队在 2026-10-13 为**整个数据集**否决过的"只保留有 transcript 的"过滤。
> 那次否决是对的（通用数据集会损失 70%）；这里采用是对的（奖励模型的职责是给**生成脚本**打分，
> 不是代表 TikTok）。两者不矛盾。

### 3.3 切分

**不是我们做的**，沿用 preprocess 的结果：**按博主整体切分**，80/10/10，seed 42。
已验证任意两 split 间**博主零重叠**。

| split | 行数 | 博主数 | 视频数≥3 的博主 |
|---|---|---|---|
| train | 8,428 | 6,192 | 331 |
| val | 935 | 769 | 34 |
| test | 974 | 747 | **48** |

分组切分是必需的：实测**博主身份单独解释结局方差的 63%–66%**（EDA 当时报的是 46–57%）。
按行 i.i.d. 切分的话，模型靠记住博主的固定词汇就能刷出虚高分数。

### 3.4 评估

两个 estimand，**博主内的那个是主要的**：

- **边际（跨博主）**：被博主效应抬高，一个只学会"大号发什么题材"的模型也能拿高分
- **博主内**：只比较同一博主自己的视频，完全条件掉上面那 65% 的混淆，**且与部署任务一致**
  （部署时是固定 brief 下比较候选，不附带博主）

五个指标：

| 指标 | 算法 |
|---|---|
| Spearman ρ | 秩的 Pearson 相关 |
| bootstrap CI | 行重抽 1000 次取 2.5/97.5 百分位 |
| 二值化 AUC | 保留 y 的上下 30% 尾部、丢中间 40%，算 ROC AUC |
| 博主内 Spearman | 每个博主内转**居中秩** `(rank−0.5)/n`，汇总后算一个 ρ |
| **pairwise accuracy** | `sign(yᵢ−yⱼ)` 与 `sign(pᵢ−pⱼ)` 一致即正确；随机水平 0.500 |

两个实现细节值得记下来：

1. **居中秩里的 `−0.5` 是修过的一个真 bug**。用常规 `rank/n` 时，完全并列的组映射到 `(n+1)/(2n)`，
   **该值随组大小变化**，于是常数预测器会被编码成"这个博主发了几条视频"，刷出 0.18 的假相关。
   加 `−0.5` 后并列恒为 0.5，常数预测器得分恰为 0。
2. **博主内配对是穷举不是抽样**。test 里只有 48 个博主有 ≥3 条视频，**只有 548 个不同配对**。
   早先版本从这 548 对里有放回抽 20,000 次，报出了并不存在的精度。CI 也改成**按博主**重抽。

### 3.5 分位数归一化 + 权重

三个 log-rate 在对数尺度上 sd 分别是 0.630 / 0.431 / 0.210，相差三倍；比率尺度相差两个数量级。
**直接对原始预测加权求和会被 shares 主导**，权重写 0.3 并不产生 30% 的影响力，前端滑块会形同虚设。

所以先把每个预测经过**训练集预测的经验 CDF**映射到 `[0,1]`，再加权。
默认权重 `{likes 0.2, comments 0.3, shares 0.5}` 是**产品判断，不是拟合值**。

---

## 4. 为什么 `eb`（经验贝叶斯平滑）不行

计划书 §3.4 第 1 层规定了平滑比率 `(count + α)/(views + β)`，β = 1000，即"先验携带 1000 次播放的证据量"。
这对播放量在千级的语料是合理默认。**但本语料的中位播放量是 1,511 万。**

跑 `--eb-diagnostic` 可复现（输出存在 `results/eb_diagnostic.txt`）：

```
prior weight on a row = beta / (views + beta)

  weight q0.01  1.002e-05  (0.0010%)
  weight q0.5   6.615e-05  (0.0066%)     ← 中位行先验权重万分之零点六六
  weight q0.99  8.650e-02  (8.6505%)
  rows with weight > 1%   : 274 / 10,337 (2.651%)

  per metric, eb vs raw:
    likes     |eb-raw| median=0.00001  sd(raw)=0.2095  Spearman(raw, eb)=0.999858
    comments  |eb-raw| median=0.00005  sd(raw)=0.4307  Spearman(raw, eb)=0.999057
    shares    |eb-raw| median=0.00003  sd(raw)=0.6298  Spearman(raw, eb)=0.998365
```

**论证分三步：**

1. **机制上**：先验权重中位数 0.0066%，只有 2.65% 的行权重超过 1%。先验几乎没有参与运算。
2. **目标上**：`|eb − raw|` 的中位数是 0.00001–0.00005，而目标本身的标准差是 0.21–0.63。
   **差异比信号小四个数量级。**
3. **序关系上**：`Spearman(raw, eb) = 0.998–0.9999`。两个目标**诱导出的是同一个排序**。
   而我们所有指标都是排序指标，所以 **`eb` 在原理上就不可能改变结果。**

留出集结果印证了这一点——`eb` 和 `raw` 逐格几乎相同（见第 5 节表），
差异完全落在 ±0.05 的区间宽度之内。

**结论**：计划书的 EB 平滑在本语料上是**惰性的**，不是"效果不明显"，而是**数学上不起作用**。
这同时回答了数据处理说明第 7 节那个待讨论项（"播放量阈值 1000 对 comments 偏低，比率噪音大"）：
在这个子集上噪音不是瓶颈，**提高阈值或加平滑都不值得做**。

代码保留了 `eb` 变体，但它的价值只是**作为这个论证的可复现证据**，不建议采用。

---

## 5. 结果（test，n = 974）

`no_caption` 文本变体（唯一可部署的那一族）：

| 级 | 目标变体 | 结局 | ρ | 博主内 ρ | 博主内 pairwise acc. [95% CI] |
|---|---|---|---|---|---|
| 0 均值 | — | 三者 | 0.000 | 0.000 | 0.500 |
| 1 元数据 | raw | likes | +0.195 | −0.017 | 0.521 [0.47, 0.57] *不显著* |
| | | comments | +0.035 *不显著* | +0.048 | 0.512 [0.46, 0.57] *不显著* |
| | | shares | +0.192 | +0.076 | 0.556 [0.50, 0.61] *不显著* |
| **2 TF-IDF** | **raw** | likes | **+0.342** | **+0.305** | **0.602 [0.56, 0.67]** |
| | | comments | **+0.284** | **+0.312** | **0.593 [0.53, 0.64]** |
| | | shares | **+0.377** | **+0.261** | **0.637 [0.57, 0.70]** |
| 2 TF-IDF | eb | likes | +0.342 | +0.276 | 0.593 [0.55, 0.66] |
| | | comments | +0.288 | +0.311 | 0.593 [0.53, 0.64] |
| | | shares | +0.375 | +0.247 | 0.630 [0.57, 0.69] |
| 2 TF-IDF | creator_resid ★ | likes | +0.322 | +0.204 | 0.571 [0.52, 0.64] |
| | | comments | +0.244 | +0.290 | 0.584 [0.53, 0.62] |
| | | shares | +0.362 | +0.263 | 0.640 [0.58, 0.69] |

★ = 当前选型器选中的配置。

**梯级确立的三件事：**

1. 常数预测器精确返回 0.000 / 0.500 —— 评估框架本身没有在制造信号
2. **元数据在任何目标变体、任何结局上的博主内 pairwise 都不显著**（全部 CI 覆盖 0.500）。
   它约 0.19 的边际 ρ 是**博主间假象**——学的是"哪些博主发多长的视频"。
   所以 TF-IDF 在博主内取得的成绩**无法用长度或格式解释**
3. TF-IDF 在每个结局、每个指标上都超过下面两级

**置换检验**（打乱训练标签重拟合 100 次，评未打乱的 test）：

| 结局 | null 均值 | null sd | 观测 ρ | z |
|---|---|---|---|---|
| likes | +0.0057 | 0.0324 | +0.3416 | **10.4** |
| comments | −0.0016 | 0.0363 | +0.2842 | **7.9** |
| shares | +0.0033 | 0.0343 | +0.3773 | **10.9** |

null 分布居中于零到小数点后三位 —— 这是"设计矩阵构造、目标变换、分组切分、评估代码**均无泄漏**"
的最强证据。

**核心结论**：生成脚本可提供的文本（hashtag + 屏幕文字 + 口语内容，**不含 caption**）
对单次播放互动率有可提取的预测信息，且**不可归约为**时长、文本长度、hashtag 数或博主身份。
效应温和——博主内 pairwise 0.64 意味着**约每三次比较就有一次排错**。

---

## 6. 推翻 / 改变了计划书的哪些设定

| # | 计划书原文 | 实际做法 | 理由 |
|---|---|---|---|
| 1 | **M2.9**：三个二分类器（high vs low），TF-IDF + LogisticRegression，评 AUC | **一个多输出回归 + 分位数加权成单标量**，主指标 Spearman + pairwise accuracy | preprocess 实际产出的是连续目标，原文的 high/low 列根本不存在，**按原文跑不起来**；且下游只需序关系。TF 2026-10-12 也明确要求 Spearman + pairwise accuracy |
| 2 | **§3.4 第 1 层**：平滑比率 `(count+α)/(views+β)`，β=1000 | 实现为 `eb` 变体并**论证其无效**，不推荐采用 | 中位播放量 1,511 万，先验权重 0.0066%，`Spearman(raw,eb)=0.999`。见第 4 节 |
| 3 | **§3.4 第 2 层**：log10(views) × 时长分桶百分位 | **完全不做**（曾实现为 `vd_resid`，本次已删除） | 团队已在 `config/pipeline.yaml` 把该参数标注为"preference_builder (MS3) 用，preprocess 不用"；实测它对 TF-IDF 级几乎无影响，徒增复杂度 |
| 4 | **§3.4 第 3 层**：creator 残差作为必做预处理 | 降为**可选训练目标变体** `creator_resid`，由验证集择优 | 它剥掉真混淆，但也可能剥掉真信号（一贯会写钩子的博主，那正是我们要学的）。这是真实 trade-off，应由数据判定而非先验拍板 |
| 5 | **§3.4 第 4 层**：high/low 标签在 preprocess 产出 | **下移到 M2.8 preference_builder**，用 scorer 的连续分数现场切阈值 | 标签的唯一消费者就是偏好对构造。放在 preprocess 会把阈值钉死，改一次要重跑整条 pipeline；也会逼 scorer 做分类、丢掉"差距有多大"的信息 |
| 6 | **M2.8**：shares / comments / saves **三套独立偏好对** | **一套偏好对 + 一个权重向量**，`optimize_for` 决定权重 | 省掉 2/3 的构造工作。计划书 **M3.2 第 3 点自己就写了**"一个 adapter 用 prompt 里的 optimize_for 区分，更省资源，建议优先尝试"——本方案让它自动成立 |
| 7 | **M2.9 完成标准**："test AUC 明显高于 0.5" | **保留 AUC**（0.70–0.75，达标），但主指标换成 Spearman + pairwise accuracy | TF 2026-10-12 指定的评估方式；AUC 丢弃中间 40% 的数据 |
| 8 | 指标集 shares / comments / **saves** | **likes / comments / shares** | TF 2026-10-12 指定。`saves`(`collect_count`) 仍被计算但不作目标 |
| 9 | — （计划书无此设定） | **新增：部署模型只在 `no_caption` 变体里选** | 用含 caption 的文本训练、无 caption 的文本服务，是 train/serve 错配。实测在 transcript 子集上 `no_caption` 的博主内指标**反而更好**，所以这条不花代价 |
| 10 | — （计划书无此设定） | **新增：训练/评估限制在有 transcript 的子集** | 见 3.2。去 caption 后全量数据中位只剩 2 词 |
| 11 | — （计划书无此设定） | **新增：博主内 estimand、pairwise accuracy、置换检验、按博主的 cluster bootstrap** | 博主效应解释 65% 方差，不做博主内评估就看不出模型到底学没学到文本 |

### 未解决、留给团队的冲突 ⚠️

`src/shared/schemas.py` 里 `Metric = Literal["shares","comments","saves"]`，
而 scorer 的目标是 `likes / comments / shares`。

即 **`Brief.optimize_for` 能选 scorer 不建模的 `saves`，却选不了它建模的 `likes`。**

`score.weights_for_metric()` 对 `saves` 会抛出带说明的异常，不会静默出错。
**没有单方面修改 `schemas.py`**，因为那会改动前端契约（Nate 的工作），需要团队决定。

---

## 7. 已知缺陷（合并前应处理）

1. **选型薄弱**。验证集只有 935 行、34 个 ≥3 视频的博主。被选中配置在 val 上的博主内 pairwise
   分别是 0.503 / 0.568 / 0.511，**两个等同掷硬币**，选择实际由单个噪声数字驱动。
   后果：选中的 `creator_resid` 在 test 上两个汇总指标都垫底（见第 5 节）。
   **三个目标变体的区间彼此重叠、统计上不可区分，建议直接默认 `raw`**（最简单、最好讲）。
   本次未改，留给团队决定。
2. **Spearman 的 bootstrap 按行重抽，没有按博主聚类**。test 中位博主只贡献 1 条视频，
   影响轻微，但区间**略偏松**，应改用 cluster bootstrap。博主内 pairwise 的 CI 已正确聚类。
3. **完全未调参**。α=1 是 sklearn 默认值，TF-IDF 截断凭判断。p/n≈3 时结果必然对 α 敏感。
   报告的数字是该模型类的**下界**。应在**训练集博主**上做分组交叉验证，这同时解决缺陷 1。
4. **无时间验证**。`date_posted` 可得但未用，对漂移无发言权。
5. **`io_local.py` 是 `src/shared/` 的重复**。并回 `src/scorer/` 时**必须删掉它**，改用 shared。
6. **博主内指标基础薄**：48 个博主 / 207 行 / 548 个配对，区间半宽 ±0.05 是精度上限。
   基于该 estimand 对**模型间差异**下结论一般不成立；对**与随机的差异**下结论成立。

此外有两条外部效度限制，**换任何模型都无法修复**：

- **结局上的选择效应**：中位播放量 1,511 万，样本取自互动度分布极右尾，且选择机制未记载。
  模型回答的是"在已经爆红的视频里谁更爆"，**不是**"这个脚本会不会成功"。
- **分母内生**：`views` 是推荐算法的产物，除以它是在条件于一个后处理变量。

---

## 8. 下一步

1. **v2：微调 DistilBERT / ModernBERT**（TF 指定梯级的第三级），同一子集、同一切分、同一套指标。
   两个问题：上下文编码器能否以超过区间宽度的幅度胜出；**共享编码器 + 三个头**是否优于三个独立头
   （这是多任务结构第一次真正能起作用的地方，因为现在本质是三个独立回归）。
   TF-IDF 是词袋，看不见语序——*"this is not a scam"* 和 *"this is a scam"* 在它看来几乎相同。
2. **排序损失**。现在是逐点 MSE，而所有指标都是排序指标，下游 DPO 本身也是成对方法。
   在博主内配对上用 RankNet 式目标是自然的下一步。
3. **统计修正**：cluster bootstrap、分组交叉验证调参、默认改 `raw`、按时间留出评估、
   按播放量分层的敏感性分析。
4. **给 M2.8 的两条直接结论**：
   - 博主内 pairwise 0.64 意味着**朴素构造的偏好对约三分之一会被标反**。
     配对必须要求**足够大的分数间隔（margin）**，阈值从分数分布读出，不要猜。
   - **`comments` 在所有设定下都最弱，不应单独驱动配对构造。**

---

## 9. 文件清单

```
ms2_scorer/
├── README_zh.md              本文件
├── config.yaml               冻结的 scorer 配置（主仓库 config/pipeline.yaml 的子集）
├── pyproject.toml
├── scorer/
│   ├── io_local.py           自足的 config/IO/manifest helper（并回仓库时删除）
│   ├── normalize.py          分位数归一化（单独成模块，保证 pickle 路径稳定）
│   ├── train_scorer.py       训练 + 梯级对照 + 选型 + 落盘；--inspect / --eb-diagnostic
│   └── score.py              推理：Script JSON → 标量分数
├── tests/test_scorer.py      33 个测试
└── results/
    ├── metrics.json          全部配置 × 结局 × 指标
    ├── manifest.json         数据血缘（input_version / git_commit / 参数 / 行数）
    ├── train_run.log         训练日志
    └── eb_diagnostic.txt     第 4 节论证的原始输出
```

`normalize.py` 单独成模块是有原因的：拟合好的归一化器会被 pickle 进 `model.joblib`，
而由 api_service / evaluator 等**其他进程**反序列化。pickle 按导入路径记录类，
定义在以脚本方式运行的模块里会被记成 `__main__.PercentileNormalizer`，别处加载不到。
**这是修过的一个真 bug，不要把它挪回 `train_scorer.py`。**
