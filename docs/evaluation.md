# Small-GoT 评测部分：说明

> 负责人：Chenni ｜ 最后更新：2026-12-09 ｜ 分支：`feature/eval`
>
> 本文说明怎样把模型的预测转成官方评测脚本的输入（`merge.jsonl`）、怎样运行官方评测脚本、S0 匀速基线怎么做，以及目前的结果。
> 数据格式以 Wanjing 的 [`data_interface.md`](data_interface.md) 为准，模型输出格式以 Leijie 的 [`model_results.md`](model_results.md) 第 4 节为准，本文不重复。

---

## 0. 一页总结

| 事项 | 状态 |
|---|---|
| 预测 → `merge.jsonl` 转换 | ✅ Q1–Q9 全部完成；S0 / S1 / S3 / S4 / S5 / 真值共 79 个文件 |
| 句子格式 | ✅ 和标签逐字一致（测试集 + 训练集 14,058 个样本，9 个节点） |
| 官方评测脚本 | ✅ 已在本地运行；真值 9 个节点全部满分（见第 5 节） |
| S0 匀速基线 | ✅ 完成 |
| 官方结果 | ✅ S0 / S1 / S3 / S4 / S5：Q9 L2 与碰撞率；S3 / S4 / S5：Q8、Q1–Q7（见第 7 节）。模型为 `results/` 中 2026-12-07 / 12-09 的最终版本 |
| 成本测量（假设 2） | ✅ 参数量、训练时间、推理时间、通信数据量（见第 8 节） |
| 结果图示 | ✅ 重要结果的图和要点，见 [`eval_charts.md`](eval_charts.md) |

---

## 1. 评测流程

```
results/<model>/.../test_predictions.jsonl   模型的数字答案
              │
              ▼
smallgot/eval/sentences.py                   数字 → 答案句子（句式同 data_interface.md 第 6.1 节）
              │
              ▼
smallgot/eval/merge.py                       原始 json 条目 raw_entries(i) + "outputs" 字段
              │
              ▼
runs/eval/<model>/.../merge_q<k>.jsonl        官方评测脚本的输入
              │
              ▼
smallgot/eval/official.py                    调用官方脚本 Data/LLaVA/scripts/eval_v2v4real_3d_grounding.py
              │
              ▼
runs/official/<model>/.../q<k>.txt / .json    官方输出（原文 + 解析后的指标）
              │
              ▼
smallgot/eval/report.py                      各模型 3 个种子的均值 ± 标准差表格
smallgot/eval/charts.py                      图（docs/figures/*.png，用于 eval_charts.md）
```

- 官方脚本每次只评一个节点，所以**每个模型 × 种子 × 节点**各一个 `merge.jsonl`。
- `merge.jsonl` 每行 = 官方测试 json 中的一条原始条目（字段原样保留）+ 一个 `outputs` 字段（模型答案句子）。
- S0、S1 只有 Q9；S3 有 Q1–Q9；S4 有 Q4–Q9（跳过 Q1–Q3）；S5 有 Q1–Q5、Q8、Q9（跳过 Q6、Q7）。

---

## 2. 准备工作

### 2.1 数据

| 需要什么 | 用途 | 大小 |
|---|---|---|
| `dataset_jsons.zip`（问答 json） | 生成 `merge.jsonl`、S0 | 0.16 GB（解压后约 1.4 GB） |
| `dataset_processed_features_and_gt.zip` | 运行官方脚本（碰撞检测要读真值框和位姿） | 22.07 GB |

下载地址见 [`data_interface.md`](data_interface.md) 第 1.1 节。**两个 zip 的目录结构不同：**

| zip | zip 内的路径 | 解压到 |
|---|---|---|
| `dataset_jsons.zip` | `DMSTrack/V2V4Real/official_models/...`（带完整前缀） | `Data/` |
| `dataset_processed_features_and_gt.zip` | `no_fusion_keep_all/...`、`cobevt/...` 等（**没有前缀**） | `Data/DMSTrack/V2V4Real/official_models/` |

- 22 GB 的 zip 里共 12 个文件夹，本项目只需要 `no_fusion_keep_all`（测试集，3.8 GB）和 `train_no_fusion_keep_all`（训练集，5.2 GB）。其余是原文其他融合方法（`cobevt`、`attfuse`、`early`、`v2xvit` 等）的结果。
- zip 内没有重复文件，也不会覆盖问答 json。
- 解压后用 `python -I tools/check_data.py --split test`（以及 `--split train`、`check_labels.py`）验证。

### 2.2 官方脚本的运行环境

不需要原文 DMSTrack `docs/SETUP.md` 的完整安装（Python 3.7、CUDA、spconv、open3d）。评测脚本实际只用到下面这些包：

```bash
python -m venv Data/.venv_eval
Data/.venv_eval/Scripts/python.exe -m pip install numpy numba scipy opencv-python matplotlib torch shapely glob2 pillow pytest
```

- 环境放在 `Data/` 下，不进 git。已在 Windows 11 + Python 3.14 上验证。
- `official.py` 会自动设置两项环境变量，不需要手动设置：
  - `PYTHONPATH`：同原文 `Data/DMSTrack/DMSTrack/dmstrack_init_env.sh`（AB3DMOT、Xinshuo_PyToolbox、V2V4Real、DMSTrack）；
  - `NUMBA_DISABLE_JIT=1`：新版 numba 无法编译 AB3DMOT 的 `roty`（矩阵中整数和小数混用）。关闭编译后函数以普通 Python 运行，计算结果相同，只是更慢（一次 Q9 评测约 1.5 分钟）。

---

## 3. 怎么运行

在仓库根目录执行（`py` 指 `Data/.venv_eval/Scripts/python.exe`）：

```bash
py -m smallgot.eval.s0                                           # S0 预测 → results/s0/test_predictions.jsonl
py -m smallgot.eval.merge --results results --out runs/eval \
    --nodes q1 q2 q3 q4 q5 q6 q7 q8 q9                           # 所有模型 + 真值的 merge.jsonl
py -m smallgot.eval.official --jobs 4                            # 官方评测，4 个并行（79 个文件约 5 分钟）
py -m smallgot.eval.report                                       # 表格 → runs/official/results.md
py -m pytest -q tests/test_sentences.py tests/test_merge.py tests/test_s0.py tests/test_official.py
```

常用选项：

| 命令 | 选项 | 作用 |
|---|---|---|
| `merge` | `--pred <file> --out <dir>` | 只处理一个预测文件 |
| `merge` | `--truth --out <dir>` | 只生成真值文件 |
| `official` | `--skip-existing` | 已经评过的跳过（例如 S4 出来后只补跑 S4） |
| `official` | `--runs s4/seed0 s4/seed1 --nodes q9` | 只跑指定的 run 和节点 |

各节点的官方参数（由 `official.py` 按 `Data/LLaVA/scripts/v1_5/eval/eval_v2v4real_3d_grounding_nq<k>.sh` 设置）：

| 节点 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 |
|---|---|---|---|---|---|---|---|---|---|
| `--qa-type-id` | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
| `--num-future-waypoints` | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 6 | 6 |
| 官方指标 | F1 | F1 | F1 | F1 | L2 | 准确率 | L2 | L1 | L2、碰撞率 |

其余参数相同：`--simplified --multiple-output --max-num-answer-objects 3`，`--npy-save-path` 为测试集的 `no_fusion_keep_all/npy`。

---

## 4. 代码和输出

| 文件 | 内容 |
|---|---|
| [`smallgot/eval/sentences.py`](../smallgot/eval/sentences.py) | 9 个节点的答案 → 句子；坐标保留 1 位小数 |
| [`smallgot/eval/merge.py`](../smallgot/eval/merge.py) | 生成 `merge.jsonl`，并计算 Q9 的 L2（官方定义，见第 9 节） |
| [`smallgot/eval/s0.py`](../smallgot/eval/s0.py) | S0 匀速基线 |
| [`smallgot/eval/official.py`](../smallgot/eval/official.py) | 运行官方脚本，保存原始输出并解析指标 |
| [`smallgot/eval/report.py`](../smallgot/eval/report.py) | 汇总表格（均值 ± 标准差，标准差为样本标准差） |
| [`smallgot/eval/cost.py`](../smallgot/eval/cost.py) | 成本测量：参数量、训练时间、推理计时、通信数据量 |
| [`smallgot/eval/charts.py`](../smallgot/eval/charts.py) | 画 [`eval_charts.md`](eval_charts.md) 用的图，输出到 `docs/figures/` |
| `tests/test_sentences.py`、`test_merge.py`、`test_s0.py`、`test_official.py`、`test_cost.py` | 单元测试（32 个，不需要数据） |

**输出目录**（`runs/` 不在 git 里，随时可以重新生成）：

```
runs/
├── eval/<run>/          merge_q<k>.jsonl、l2_q9.json
└── official/
    ├── <run>/           q<k>.txt（官方脚本原始输出）、q<k>.json（解析后的指标）
    ├── summary.json     所有 run × 节点的指标
    └── results.md       第 7 节的表格
└── cost/cost.json       第 8 节的原始数字
```

`<run>` 为 `truth`、`s0`、`s1/seed{0,1,2}`、`s3/seed{0,1,2}`、`s4/seed{0,1,2}`、`s5/seed{0,1,2}`。

**`outputs` 句子示例：**

| 节点 | 示例 |
|---|---|
| Q1 | `There is a car at (-24.8,-2.3) visible to you. ` / `There is no notable object visible to you.` |
| Q5 / Q7 | `There is a car at (-20.5,-0.1) moving forward. The predicted future trajectory is [(32.9,1.6)]. ` |
| Q6 | `CAV_EGO is at (0.0,0.0) moving forward. Its planned future trajectory is [(47.1,1.4)]. CAV_EGO is a notable object. Its planned future trajectory is its predicted future trajectory. ` |
| Q8 | `The suggested speed setting is: fast. The suggested steering setting is: slightly right.` |
| Q9 | `The suggested future trajectory is [(-68.0,3.4),(-59.9,1.4),(-51.8,0.5),(-43.9,0.6),(-35.5,0.4),(-26.8,0.3)].` |

---

## 5. 验证

| 检查 | 方法 | 结果 |
|---|---|---|
| 句子格式 | 每条标签用 `qa_parser` 解析成数字，再用 `sentences.py` 写回句子，和原文比较 | 测试集 3,446 + 训练集 10,612 个样本，9 个节点全部逐字一致 |
| 官方脚本接通 | 真值文件（`outputs` = 标准答案）跑 9 个节点 | 全部满分：F1、准确率 = 1，L2、碰撞率、L1 = 0，解析错误率 = 0 |
| L2 一致性 | 官方脚本的 Q9 L2 vs `merge.py` 算出的 L2 | S0、S1、S3、S4、S5 全部 13 次运行一致（差别 < 1e-6 m） |
| 转换精度 | `merge.py` 算出的 Q9 L2 vs `results/*/test_metrics.json` 中的 `test_q9_l2_official_*` | S1、S3、S4、S5 共 12 次运行全部相差 ≤ 0.003 m（来自句子只保留 1 位小数） |
| Q1 F1 | 直接用浮点数预测和标签按 4 m 贪心匹配重算，和官方比较 | S3 三个种子一致（如 0.5882 vs 0.5884） |
| S0 位置来源 | json 位姿算出的提问车位置 vs 问题文字 "I am CAV_k at (x, y)" | 最大差 0.05 m（四舍五入） |
| S0 时间步长 | 用 t + 5k 帧的位姿推出的轨迹 vs Q9 标签（2,906 个样本） | 最大差 0.05 m，确认 1 个航点 = 5 帧 = 0.5 s |

---

## 6. S0 匀速基线

**做法：** 不训练任何模型。用提问车在 t−1 和 t 两帧的位置算出每帧位移，假设未来 3 s 保持不变，外推出 6 个点（0.5 s … 3.0 s，即 5、10、…、30 帧）：

```
traj[k] = p(t) + 5·(k+1) · (p(t) − p(t−1)),   k = 0 … 5
```

- **位置来源：** 每条问答条目中的 `cav_ego_lidar_pose` 和 `cav_1_lidar_pose`（4×4 位姿），换算到 ego(t) 坐标：`T = inv(ego_pose(t)) @ asker_pose`。只需要问答 json。
- **时间步长：** 10 Hz（1 帧 = 0.1 s），已在数据上确认（见第 5 节）。
- **每个场景的第一帧**没有 t−1（9 个场景 × 2 辆提问车 = 18 个样本），按 `data_interface.md` 第 2 节的约定，t−1 用 t 帧代替，即外推为静止。
- 没有随机性，只跑一次。输出格式和 S1 / S3 的 `test_predictions.jsonl` 相同（只有 `q9`）。

---

## 7. 官方评测结果（测试集）

模型为 2026-12-07（S1、S3，Leijie）和 2026-12-09（S4、S5，Yuxi）提交到 `results/` 的最终版本。S1、S3、S4、S5 为 3 个种子（0、1、2）的均值 ± 标准差；S0 只跑一次。全部由官方脚本计算（`runs/official/results.md`）。

表中 **原文** 行来自 V2V-GoT 论文的表 I、表 II，放在对应的我们的模型后面：S1 对应 V2V-LLM（论文表 I 中改为读两个时刻特征的版本），S3 对应 V2V-GoT，S4 对应 Simplified Perception，S5 对应 Simplified Prediction。原文只报告一次结果，没有 ±；原文没有给的项写 —。图示版见 [`eval_charts.md`](eval_charts.md)。

### 7.1 Q9 L2（m）

| 模型 | 1 s | 2 s | 3 s | 平均 |
|---|---|---|---|---|
| S0 | 0.63 | 1.20 | 1.92 | 1.25 |
| S1 | 2.75 ± 0.30 | 4.59 ± 0.51 | 6.52 ± 0.68 | 4.62 ± 0.50 |
| 原文 V2V-LLM | 2.90 | 4.91 | 6.98 | 4.93 |
| S3 | 1.03 ± 0.06 | 1.66 ± 0.09 | 2.30 ± 0.10 | 1.66 ± 0.08 |
| 原文 V2V-GoT | 1.65 | 2.63 | 3.59 | 2.62 |
| S4 | 1.03 ± 0.06 | 1.66 ± 0.10 | 2.31 ± 0.13 | 1.67 ± 0.10 |
| 原文 Simplified Perception | — | — | — | 2.84 |
| S5 | 1.02 ± 0.06 | 1.65 ± 0.09 | 2.30 ± 0.11 | 1.66 ± 0.08 |
| 原文 Simplified Prediction | — | — | — | 3.24 |

### 7.2 Q9 碰撞率（%）

| 模型 | 1 s | 2 s | 3 s | 平均 |
|---|---|---|---|---|
| S0 | 0.06 | 0.23 | 1.65 | 0.65 |
| S1 | 0.34 ± 0.29 | 4.92 ± 1.14 | 11.77 ± 4.33 | 5.68 ± 1.33 |
| 原文 V2V-LLM | 0.75 | 2.87 | 4.93 | 2.85 |
| S3 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.41 ± 0.33 | 0.14 ± 0.11 |
| 原文 V2V-GoT | 0.12 | 1.92 | 3.45 | 1.83 |
| S4 | 0.00 ± 0.00 | 0.01 ± 0.02 | 2.09 ± 1.39 | 0.70 ± 0.47 |
| 原文 Simplified Perception | — | — | — | 1.89 |
| S5 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.41 ± 0.33 | 0.14 ± 0.11 |
| 原文 Simplified Prediction | — | — | — | 2.17 |

各种子的 3 s 碰撞率（种子 0 / 1 / 2）：

| 模型 | 3 s 碰撞率（%） |
|---|---|
| S1 | 12.97 / 15.38 / 6.96 |
| S3 | 0.20 / 0.78 / 0.23 |
| S4 | 0.49 / 2.76 / 3.02 |
| S5 | 0.20 / 0.78 / 0.23 |

### 7.3 Q8

| 模型 | 速度准确率（%） | 转向准确率（%） | L1 |
|---|---|---|---|
| S3 | 93.45 ± 0.53 | 98.19 ± 0.31 | 0.0874 ± 0.0047 |
| 原文 V2V-GoT | — | — | 0.0876 |
| S4 | 90.22 ± 3.27 | 98.15 ± 0.22 | 0.1205 ± 0.0302 |
| 原文 Simplified Perception | — | — | 0.0958 |
| S5 | 93.43 ± 0.57 | 98.15 ± 0.29 | 0.0878 ± 0.0054 |
| 原文 Simplified Prediction | — | — | 0.0900 |

L1 = 每个样本 |速度档位差| + |转向档位差| 的平均（官方输出中的 `action_edit_dist`）。

### 7.4 Q1–Q7

| 模型 | Q1 F1（%） | Q2 F1（%） | Q3 F1（%） | Q4 F1（%） | Q5 L2 3 s（m） | Q6 准确率（%） | Q7 L2 3 s（m） |
|---|---|---|---|---|---|---|---|
| S3 | 74.71 ± 0.68 | 60.60 ± 2.39 | 19.04 ± 3.06 | 81.44 ± 3.93 | 9.03 ± 1.09 | 90.79 ± 1.59 | 8.95 ± 0.86 |
| 原文 V2V-GoT | 52.5 | 30.1 | 44.0 | 60.8 | 8.05 | 87.4 | 7.61 |
| S4 | — | — | — | 78.18 ± 5.86 | 10.38 ± 0.46 | 90.40 ± 1.79 | 10.26 ± 0.18 |
| 原文 Simplified Perception | — | — | — | 58.0 | 8.18 | 82.0 | 7.66 |
| S5 | 74.71 ± 0.68 | 60.60 ± 2.39 | 19.04 ± 3.06 | 81.44 ± 3.93 | 9.03 ± 1.09 | — | — |
| 原文 Simplified Prediction | 52.5 | 30.1 | 44.0 | 60.8 | 8.05 | — | — |

- F1 均为 4 m 阈值。官方脚本还输出 0.5 / 1 / 2 m 阈值的 F1，以及 precision、recall，见 `summary.json`。
- S4 跳过 Q1–Q3，S5 跳过 Q6、Q7，所以没有这些项。原文的两种简化图也一样。
- 原文表 II 中 Q5、Q7 只写 "L2 (m)"，没有说明是哪个时间点或怎么平均；表中和我们的 3 s 值放在一起。原文 F1 的距离阈值也没有说明。
- Q1–Q4 F1 和 `smallgot/training/grounding.py`（`results/s3_grounding_f1.json`、`results/s4_grounding_f1.json`）的结果一致；Q9 L2 和 `model_results.md`、`s4_results.md`、`s5_results.md` 一致（差别 ≤ 0.01 m，来自句子中坐标保留 1 位小数）。

---

## 8. 成本测量（假设 2）

运行方式（在仓库根目录；`--skip-inference` 只算参数量、训练时间和通信量，几秒钟）：

```powershell
Data/.venv_eval/Scripts/python.exe -m smallgot.eval.cost --out runs/cost/cost.json
```

完整运行约 10 分钟（CPU），内存占用小于 1 GB。模型同第 7 节。

### 8.1 汇总

| | S1 | S3 | S4 | S5 | V2V-GoT（原文） |
|---|---|---|---|---|---|
| 参数量 | 862,580 | 862,509 | 862,509 | 862,509（用 S3 的权重） | LLaVA-v1.5-7B + LoRA（官方脚本 `--model-base liuhaotian/llava-v1.5-7b`） |
| 训练时间（s，种子 0 / 1 / 2） | 656 / 587 / 572 | 1,567 / 1,877 / 1,188 | 1,537 / 1,725 / 1,598 | 不另外训练 | 原文只写了 NVIDIA H100-80GB、batch size 32、10 个 epoch，没有给时间 |
| 推理时间（ms / 样本，batch 1） | 2.59 ± 0.18 | 7.08 ± 0.09 | 4.96 ± 0.06 | 6.41 ± 0.10 | 原文没有给 |
| 推理时间（ms / 样本，batch 64） | 0.18 ± 0.02 | 0.42 ± 0.00 | 0.32 ± 0.02 | 0.43 ± 0.03 | 原文没有给 |
| 通信数据量（每帧，平均 / 最大） | 498 B / 1,260 B | 546 B / 1,308 B | 546 B / 1,308 B | 498 B / 1,260 B | 0.4068 MB |

### 8.2 测量方法

**参数量：** 读 `results/<model>/seed<k>/config.json` 的 `parameters`。

**训练时间：** `results/<model>/seed<k>/metrics.jsonl` 中每个 epoch 的 `time_s` 之和。

- 训练设备为 Mac（MPS），每次只训练一个 run。
- 各 run 的 epoch 数：S1 24–29，S3 37–58，S4 37–40（早停）；每个 epoch 的中位数：S1 约 22 s，S3 约 32 s，S4 约 42 s。
- `cost.py` 会把超过该 run 中位数 5 倍的 epoch 替换为中位数（用于电脑休眠等情况）；这一版模型没有这样的 epoch，表中为原始总时间。

**推理时间：**

- 机器：Intel64 Family 6 Model 198，24 线程，Windows 11；torch 2.15.0+cpu。只用 CPU。
- 计时范围：测试集全部 3,446 个样本，每个 batch 的 `prepare_batch` + 前向计算 + `to_answers`（得到各节点的答案）。不含读数据和 DataLoader。
- 先运行 3 个 batch 预热，然后完整跑 3 遍，取每个样本平均时间的中位数。表中为 3 个种子的均值 ± 标准差。
- S1 只输出 Q9；S3 输出 Q1–Q9；S4 跳过 Q1–Q3；S5 跳过 Q6、Q7。
- 加载的模型在测试集第一个 batch 上的 Q9 输出和 `results/` 中的 `test_predictions.jsonl` 一致（最大差 3e-5 m）。

**通信数据量：**

- 提问车需要从另一辆 CAV 收到：它的检测框、它的状态 `[x, y, yaw]`（3 个数），以及它的规划轨迹（6 个航点 × 2 = 12 个数）。
- 规划轨迹只有 Q6 头读取（`model_results.md` D6），所以 S1 和 S5（跳过 Q6）不需要它。
- 每个检测框按 8 个 float32 计（7 个框参数 + 1 个置信度），每个数 4 字节：每帧字节数 = 4 × (框数 × 8 + 3 + 12)，S1 / S5 不含 12。
- 框数取自测试集 `no_fusion_keep_all/npy/<另一辆车>/NNNN_pred.npy` 的行数：平均 15.18 个，最大 39 个。
- 如果同时发送 t−1 和 t 两帧的检测框，S3 / S4 平均为 1,032 B。
- 原文的 0.4068 MB 为表 I 中 V2V-GoT 和 LLM Fusion 的 Comm 列。

---

## 9. 注意事项

**Q9 L2 的定义（官方评测脚本 `eval_v2v4real_3d_grounding.py` 第 737–743 行）：**

| | 计算方式 |
|---|---|
| 1 s | 前 2 个航点（0.5 s、1.0 s）误差的平均 |
| 2 s | 前 4 个航点误差的平均 |
| 3 s | 全部 6 个航点误差的平均 |
| 平均 | 1 s、2 s、3 s 三个值的算术平均 |

对 3,446 个测试样本取平均。`merge.py` 写出的 `l2_q9.json` 中的键为 `1s`、`2s`、`3s`、`avg`。

**官方脚本中各节点的计分方式：**

| 节点 | 官方函数 | 计分方式 |
|---|---|---|
| Q1、Q2、Q3、Q5、Q7 | `evaluate_notable_objects_prediction` | 全部样本；预测物体和标签物体按距离一对一匹配 |
| Q4 | `evaluate_multiple_box_accuracy`（注释：为了和 V2V-LLM 可比） | **只统计标签和输出都有物体的样本**；一个物体在阈值内有任意一个对应物体即算匹配（不是一对一） |
| Q6 | `evaluate_is_another_cav_notable_object` | 只看 notable / not notable 的二分类准确率 |
| Q8 | `evaluate_suggested_speed_steering` | 速度、转向档位的准确率和 L1 |
| Q9 | `evaluate_future_trajectory` | L2；碰撞率用 t + 5·(k+1) 帧的真值框判断 |

所以 Q4 的 F1 和用 Q1 的方式（一对一匹配、全部样本）算出的数字不同。

**其他：**

- 句子中的坐标保留 1 位小数，和标签一致，所以本文的 L2 和 `test_metrics.json` 中直接用浮点数算的结果有 ≤ 0.003 m 的差别。
- 官方 Q9 输出中还有 NC、TTC、C（舒适度）、PDMS，在 `summary.json` 中。

---

## 10. 待办

暂无。
