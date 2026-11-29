# Small-GoT 模型部分：结果与交接说明

> 负责人：Leijie ｜ 最后更新：2026-11-29 ｜ 分支：`feature/model`
>
> 本文汇总 S1 / S3 的训练结果和统计检验，并说明其他人的工作会用到模型部分的哪些代码和文件。
> 数据格式以 Wanjing 的 [`docs/data_interface.md`](data_interface.md) 为准，本文不重复。

---

## 0. 一页总结

| 事项 | 结论 |
|---|---|
| S1（直接规划器） | 测试集 Q9 L2 平均 **4.85 ± 0.10 m**（原文 V2V-LLM 4.93 m） |
| S3（Small-GoT） | 测试集 Q9 L2 平均 **2.76 ± 0.26 m**（原文 V2V-GoT 2.62 m） |
| S1 vs S3 | S3 低 43%，按场景 bootstrap 检验显著（p < 0.0001）；去掉最极端的场景 7 后仍显著（低 22%） |
| 需要注意 | 差距有很大一部分来自停车场景（场景 7），原因是 Q8 能读到提问车自己的规划轨迹，见第 3 节，要写进 Limitations |
| 还没有的指标 | 碰撞率（需 Chenni 用官方脚本评测）、遮挡 / 非遮挡分组结果（需 Wanjing 的分组评测） |
| 还不支持的功能 | S4 / S5 的图结构切换（见第 5 节 Yuxi 部分） |

---

## 1. 主结果（测试集，3 个种子：0、1、2）

| Q9 L2（m） | 1 s | 2 s | 3 s | **平均** | 原文 |
|---|---|---|---|---|---|
| S1 | 2.40 ± 0.07 | 4.77 ± 0.08 | 7.38 ± 0.15 | **4.85 ± 0.10** | V2V-LLM 4.93 |
| S3 | 1.38 ± 0.12 | 2.73 ± 0.32 | 4.17 ± 0.36 | **2.76 ± 0.26** | V2V-GoT 2.62 |

- 每个种子：S1 = 4.90 / 4.90 / 4.74，S3 = 2.55 / 3.06 / 2.68。
- S3 的 Q8：速度准确率 82.1 ± 3.0%，转向准确率 95.4 ± 0.8%。
- "平均" = 1 s、2 s、3 s 三个 L2 的算术平均，和原文一致。
- 参数量：S3 约 844k，S1 约 844k（S1 的轨迹头加宽到 2 × 558，两者相差 < 10%，满足 proposal 的"同等规模"）。两者的编码器（约 453k）完全相同。
- 训练设置（两者相同）：AdamW，学习率 3e-4，batch 64，3% warmup + cosine，最多 100 个 epoch；按验证集 Q9 L2 选最好的 epoch，连续 10 个 epoch 不变好就停止。验证集为训练集中的场景 `[1, 17, 20, 24]`。

## 2. 统计检验（S1 − S3，Q9 L2 平均）

| 检验 | 结果 | 说明 |
|---|---|---|
| **主检验**：3,446 个测试样本逐个配对，按 9 个测试场景做 bootstrap 重抽样（10,000 次） | 差值 2.09 m，95% CI [0.24, 5.54]，p < 0.0001 | 同一场景的相邻帧高度相关，所以按场景重抽样，而不是把样本当作独立的 |
| 稳健性：去掉场景 7 | 差值 0.63 m（S1 2.90 / S3 2.28，低 22%），95% CI [0.09, 1.13]，p < 0.0001 | 结论不依赖单个场景 |
| 场景级符号检验 | S3 在 9 个场景中赢 7 个，p = 0.18 | 只有 9 个场景，这个检验太弱 |
| 逐样本 Wilcoxon 符号秩检验 | p ≈ 10⁻⁸² | 假设样本独立，p 值被严重低估，仅供参考 |
| 种子级精确置换检验（3 vs 3） | p = 0.10 | 3 个种子时可能达到的最小 p 就是 0.10；实际上 S3 的 3 个种子全部好于 S1 的 3 个种子 |

分工文档要求"两组差距小于标准差时不下结论"：S1 和 S3 的差距（2.09 m）远大于两者种子之间的标准差（0.10 m 和 0.26 m），满足要求。

**各测试场景（3 个种子的平均）：**

| 场景 | 样本数 | S1 | S3 | 差值 |
|---|---|---|---|---|
| 0 | 234 | 2.48 | 2.35 | +0.13 |
| 1 | 168 | 5.70 | 5.45 | +0.25 |
| 2 | 228 | 2.54 | 2.61 | −0.07 |
| 3 | 336 | 5.00 | 4.39 | +0.61 |
| 4 | 300 | 1.04 | 0.97 | +0.07 |
| 5 | 560 | 4.80 | 3.18 | +1.62 |
| 6 | 548 | 3.34 | 1.99 | +1.34 |
| **7** | 382 | **20.45** | **6.66** | **+13.79** |
| 8 | 690 | 0.39 | 0.39 | −0.00 |

## 3. 场景 7 和"Q8 间接泄露"

**场景 7 是什么：** 官方测试集的第 8 个场景（编号从 0 开始），共 191 帧（约 19 s）。CAV1 全程停车；ego 缓慢挪动（中位速度 1.8 m/s，3 s 内中位移动 3.3 m）；两车相距约 50 m。速度标签：CAV1 提问的 191 个样本全是 stop，ego 提问的为 169 个 very slow 和 22 个 stop。

**S1 错在哪：** 从上一帧位置可以看出车几乎没动，但 S1 仍然预测 3 s 内开出约 35 m（ego 提问误差 18.2 m，CAV1 提问误差 22.7 m）。训练集里 stop 只占 9%（测试集占 37%），S1 没学会在这类场景停车。同样全是停车的场景 8，S1 表现很好（0.39 m），所以问题出在场景 7 的场景特点上。

**S3 为什么好：** 按原文的问题文本，Q8 头能读到提问车自己的规划轨迹（`own_plan`），而 `own_plan` 和 Q9 的标准答案完全相同。所以 Q8 能比较准确地判断"要停车 / 很慢"。Q9 头本身看不到 `own_plan`，只看到 Q8 的档位（5 种速度 × 5 种转向），但"stop"这个档位已经告诉它：3 s 内几乎不动。场景 7 里 S3 的速度档位只对了 47%（主要是 stop 和 very slow 互相混淆），但这两个档位都意味着"几乎不动"，所以 Q9 误差仍降到 6.7 m。

**原文也是这样：** 原文数据中 Q8 的问题文本包含提问车的规划轨迹（"if my planned future trajectory is [...]"），Q9 的问题只包含 Q8 的答案。原文的 V2V-LLM 基线（对应我们的 S1）不使用规划轨迹。我们按"忠实复现原文"的原则保持一致，防泄露测试保证 Q9 只能通过 Q8 的档位得到这部分信息（见第 4 节）。

**建议的报告写法：** "S3 相对 S1 的优势中，有相当一部分来自停车场景：Q8 节点按原文设定读取了提问车自己的规划轨迹，从而得知目标速度档位。这与原文设定一致，但意味着 S1 vs S3 的差距不完全来自 GoT 的推理结构。去掉该场景后，S3 仍显著优于 S1（22%）。"

## 4. 模型部分的代码（`feature/model` 分支）

| 文件 | 内容 |
|---|---|
| [`smallgot/models/adapter.py`](../smallgot/models/adapter.py) | 读取 `TorchSmallGoT` 的 batch，转到提问车坐标系（`AskerFrame`），`own_plan` 和编码器输入分开 |
| [`smallgot/models/encoder.py`](../smallgot/models/encoder.py) | 共享编码器（S1 和 S3 完全相同） |
| [`smallgot/models/direct_planner.py`](../smallgot/models/direct_planner.py) | S1 |
| [`smallgot/models/small_got.py`](../smallgot/models/small_got.py) | S3：9 个头，按原文图 4a 连接；`own_plan` 只给 Q1/Q3/Q4/Q5/Q7/Q8 |
| [`smallgot/models/answers.py`](../smallgot/models/answers.py) | 模型输出 → 与 `batch["labels"]` 相同结构的答案，坐标转回 ego(t) |
| [`smallgot/models/config.py`](../smallgot/models/config.py) | `S1Config`、`S3Config`、S1 / S3 参数量对齐 |
| [`smallgot/training/train.py`](../smallgot/training/train.py) | 训练、验证、导出测试集预测；`train()` 可直接被实验框架调用 |
| [`smallgot/training/config.py`](../smallgot/training/config.py) | `TrainConfig`（S1 和 S3 共用） |
| [`smallgot/training/compare.py`](../smallgot/training/compare.py) | S1 / S3 结果汇总和统计检验（第 1–2 节的数字由它生成） |
| [`tests/`](../tests/) | 单元测试，其中防泄露测试见 `tests/test_small_got.py` |

**复现命令**（在仓库根目录执行）：

```bash
python -m pytest -q                                          # 单元测试（不需要真实数据）
python -m smallgot.training.train --model s1 --seed 0 1 2    # S1，每次训练在 Mac MPS 上约 15–20 分钟
python -m smallgot.training.train --model s3 --seed 0 1 2    # S3
python -m smallgot.training.compare --runs results           # 第 1–2 节的汇总和统计检验
```

**每次训练的输出**：训练默认写到 `runs/<s1|s3>/seed<k>/`（不在 git 里）。本文用到的 6 次训练结果已复制到仓库的 [`results/`](../results/)（`results/<s1|s3>/seed<k>/`，共约 36 MB），拉取分支即可使用；统计检验的完整输出在 [`results/s1_vs_s3.txt`](../results/s1_vs_s3.txt)。

| 文件 | 内容 |
|---|---|
| `config.json` | 模型和训练配置、参数量、设备 |
| `metrics.jsonl` | 每个 epoch 一行：训练损失、验证指标、学习率、用时（`time_s`） |
| `best.pt` | 验证集 Q9 L2 最低的权重 |
| `test_metrics.json` | 测试集 Q9 L2（1 / 2 / 3 s、平均），S3 另有各节点损失和 Q8 准确率 |
| `test_predictions.jsonl` | 测试集每个样本一行的预测，格式见下 |

**`test_predictions.jsonl` 格式**（每行一个样本，共 3,446 行）：

```json
{"scenario": 7, "t": 1397, "asker": "1",
 "answers": {"q1": {"pos": [[x, y], [x, y], [x, y]], "valid": [true, false, false]},
             "...": "...",
             "q9": {"traj": [[x1, y1], ..., [x6, y6]]}}}
```

- `(scenario, t, asker)` 和 `SmallGoTData("test")[i]["meta"]` 的同名字段一一对应，`t` 是 `global_timestamp_index`。用 `data.raw_entries(i)` 可以取到原始 json 条目。
- `answers` 的结构和 `batch["labels"]` 完全相同（去掉 `det_*`），编码表同 `data_interface.md` 第 6.1 节：
  - `q1`–`q4`：`pos [3, 2]`、`valid [3]`
  - `q5`、`q7`：额外有 `motion [3]`（−1 = 无）、`future_3s [3, 2]`
  - `q6`：`notable`、`motion`、`pos [2]`、`future_3s [2]`
  - `q8`：`speed`、`steer`
  - `q9`：`traj [6, 2]`
- **所有坐标都在 ego(t) 坐标系**（米，x 向前，y 向右），和标签相同；**没有四舍五入**，写成答案句子时请保留 1 位小数。
- Q1–Q5、Q7 的物体位置是检测框中心（标签是真值框中心）。每个答案最多 3 个物体，2 m 内已去重。Q5 / Q7 的物体就是 Q4 选出的物体。
- S1 的文件只有 `q9`。

## 5. 每个人需要看什么

### Chenni（评测、S0、成本）

1. **转成官方评测输入**：读 `results/<model>/seed<k>/test_predictions.jsonl`（格式见第 4 节），按 `data_interface.md` 第 6.1 节的句式把 `answers` 写成 `outputs` 句子，和 `raw_entries(i)` 合成 `merge.jsonl`。S3 有 9 个节点，S1 只有 Q9。
2. **真值检查（L2 应为 0）**：可以把 `SmallGoTData("test")` 的标签按同样的格式写出来，走同一条转换流程，验证评测是否接通。
3. **和 S0 对比**：S0 用同样的 `(scenario, t, asker)` 对齐即可。我们的 Q9 L2 平均值算法和第 1 节一致，可以用来交叉核对官方脚本的输出。
4. **成本测量（假设 2）**：
   - 参数量：`config.json` 的 `parameters`；
   - 训练时间：`metrics.jsonl` 每行的 `time_s`（注意：S1 和 S3 是同时在一台机器上跑的，第 3 个种子期间电脑曾休眠，有两个 epoch 的用时异常大，计算时要剔除或单独重测）；
   - 推理时间：用 `smallgot.training.train.build_model("s1" | "s3")` 加载 `best.pt` 单独计时。
5. **主结果（报告）**：第 1–3 节可以直接用。

### Yuxi（实验框架、S2、S4、S5）

1. **训练入口**：`smallgot.training.train.train(model_name, seed, cfg, s3_config, out_dir, dataset_kwargs=...)`，配置用 `TrainConfig` 和 `S3Config`。
2. **S2（只用自车信息）**：已经支持，传 `dataset_kwargs={"own_sensors_only": True}` 即可（会自动屏蔽另一辆 CAV 的状态和规划）。
3. **S4 / S5 还需要在 `SmallGoT` 里加图结构切换，目前不支持：**
   - S4（图 4b，重新训练）：去掉 Q1–Q3 头，Q4 只用编码器输出和 `own_plan`，不用上游答案；对应修改 `SmallGoT.forward` 中 Q1–Q4 的部分和 `compute_loss`。
   - S5（图 4c，不重新训练）：用 S3 的 `best.pt`（`results/s3/seed{0,1,2}/best.pt`），测试时跳过 Q6、Q7，把 Q5 的答案（`_object_answer(..., "q5", ...)`）直接作为 Q8 的输入。
   - 按分工这部分由 Yuxi 负责，Leijie 协助。建议在 `S3Config` 加一个 `graph` 选项（`"full"` / `"simplified_perception"` / `"simplified_prediction"`），改之前在群里说一下，避免两人同时改 `small_got.py`。
4. **种子和日志**：`train()` 会固定 `random`、`numpy`、`torch` 和 DataLoader 的种子；日志写在 `metrics.jsonl`。

### Wanjing（数据、分组评测）

1. **遮挡 / 非遮挡分组结果**：用 `test_predictions.jsonl` 的 `(scenario, t, asker)` 和你的分组标记对齐，就能算每组的 Q9 L2。
2. **防泄露单元测试**（`data_interface.md` 第 5 节列出的待办）已经写好，在 `tests/test_small_got.py`：
   - `test_q9_depends_on_own_plan_only_through_the_q8_class`：只改 `own_plan`，Q8 档位不变时 Q9 逐位相同；
   - `test_own_plan_reaches_only_the_allowed_heads`：Q2、Q6、Q9 不读 `own_plan`；
   - `tests/test_models.py::test_s1_does_not_read_own_plan_or_labels`。
   - 合理性检查也通过：S3 的 Q9 L2（2.76 m）没有接近 0，和原文 2.62 m 相当。
3. **Q8 多数类基线**：可以和 S3 的 Q8 准确率对照（速度 82%，转向 95%）。转向的多数类（straight）在测试集约占 89%，所以转向准确率的参考价值有限。
4. **数据代码没有改动**：`feature/model` 上的 `smallgot/data/` 和 `main` 完全一致；模型通过 `adapter.py` 读取你的格式。

## 6. 和原文的差异（模型差异带来）

**原则：忠实复现原文。** 我们使用原文的数据集、官方训练 / 测试划分、9 个节点的标签、图 4a 的节点连接、"训练时用真值答案、测试时用模型自己的答案"的做法，以及官方评测指标。下表列出的差异**全部来自同一个原因：把原文的多模态大语言模型（LLaVA-v1.5-7B）换成了小型 Transformer**，这正是 proposal 要研究的问题（GoT 在小模型上是否有用）。每一处我们都选择了在小模型上最接近原文的做法。

| # | 原文（大语言模型） | 我们（小型 Transformer） | 为什么不同 | 忠于原文的地方 |
|---|---|---|---|---|
| 1 | 每辆 CAV 的检测器特征（场景级 + 物体级）经投影层输入 LLM | 每辆 CAV 的检测框（位置、尺寸、朝向、置信度、来源）直接输入编码器 | 小模型没有 LLM 的投影层和语言接口，直接使用物体级信息；V2V-LLM 的表 5 也显示，只用物体级特征明显好于只用场景级特征 | 同样的数据来源（每辆车各自检测、不融合）、同样两帧（t−1、t）、同样两辆 CAV 及另一辆 CAV 共享的规划轨迹 |
| 2 | 9 个问题逐个提问，每次重新读取整个场景 | 场景只经过共享编码器一次，9 个头按图的顺序依次计算 | LLM 一次只能回答一个问题；小模型的 9 个问题看的是同一个场景，不需要重复编码 | 节点顺序、连接关系、每个节点的监督完全保留 |
| 3 | 上游答案以文字写进下游问题（"Context: ..."） | 上游答案以离散数值传给下游头（0/1 标记、类别 one-hot、坐标） | 小模型的头输出数字而不是文字 | 传的是"答案"本身，不传隐藏向量；信息量和原文的答案句子相同 |
| 4 | 不同问题的文字不同（例如 Q1/Q3/Q4/Q5/Q7/Q8 的问题包含提问车的规划轨迹，Q2/Q6/Q9 不包含） | 规划轨迹（`own_plan`）只给 Q1/Q3/Q4/Q5/Q7/Q8 头，不进共享编码器 | 共享编码器的输出所有头都能读到，只出现在部分问题里的信息必须绕过编码器，直接给对应的头 | 每个头能看到的信息和原文对应问题的文字逐一对齐（已在全部样本上核对）；Q9 只能通过 Q8 档位间接受益，原文同样如此（见第 3 节） |
| 5 | 答案里的物体是真值物体，每个只出现一次，最多 3 个 | 头对每个检测框打分；两辆车可能检测到同一物体，所以按概率取前 3 个，并去掉 2 m 内的重复框 | 小模型只能从检测框中选，不能像 LLM 那样直接生成坐标文字 | 传给下游和输出的答案都是"最多 3 个、互不重复的物体"，和原文一致（`S3Config.context_mode = "objects"`） |
| 6 | 坐标以文字形式读写，统一在 ego(t) 坐标系 | 模型内部在提问车坐标系里计算，输出时转回 ego(t) 坐标 | 小模型做数值回归时，以提问车为中心的坐标更容易学；LLM 读写的是文字，没有这个问题 | 刚体变换不改变任何距离，指标不受影响；输出坐标系和原文标签相同 |
| 7 | LoRA 微调预训练的 7B 模型，固定训练 10 个 epoch | 从零训练，按验证集选最好的 epoch；验证集为从官方训练集中按场景划出的 4 个场景 | 从零训练的小模型需要验证集来选模型、防止过拟合 | 官方测试集完全不参与训练和选模型 |

**补充说明（不是方法差异）：** 按分工文档，每个实验跑 3 个随机种子并做统计检验。原文只报告单次结果，这是我们额外加的。

