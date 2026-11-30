# Small-GoT 评测部分：说明

> 负责人：Chenni ｜ 最后更新：2026-11-29 ｜ 分支：`feature/eval`
>
> 本文说明怎样把模型的预测转成官方评测脚本的输入（`merge.jsonl`）、S0 匀速基线怎么做，以及目前的结果。
> 数据格式以 Wanjing 的 [`data_interface.md`](data_interface.md) 为准，模型输出格式以 Leijie 的 [`model_results.md`](model_results.md) 第 4 节为准，本文不重复。

---

## 0. 一页总结

| 事项 | 状态 |
|---|---|
| 预测 → `merge.jsonl` 转换 | ✅ Q1–Q9 全部完成，S0 / S1 / S3 / 真值共 40 个文件 |
| 句子格式 | ✅ 和标签逐字一致（测试集 + 训练集 14,058 个样本，9 个节点） |
| 真值检查 | ✅ Q9 L2 = 0 |
| S0 匀速基线 | ✅ 完成 |
| Q9 L2 | ✅ 两种定义都已算出（见第 7、8 节） |
| 官方脚本运行（碰撞率、Q1–Q8 指标） | ⏳ 需要 22 GB 特征包和 `dmstrack` 环境 |
| 成本测量（假设 2） | ⏳ 未开始 |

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
Data/LLaVA/scripts/eval_v2v4real_3d_grounding.py   官方评测：L2、碰撞率、F1、准确率、L1
```

- 官方脚本每次只评一个节点，所以**每个模型 × 种子 × 节点**各一个 `merge.jsonl`。
- `merge.jsonl` 每行 = 官方测试 json 中的一条原始条目（字段原样保留）+ 一个 `outputs` 字段（模型答案句子）。
- S1 和 S0 只有 Q9；S3 有 Q1–Q9。

---

## 2. 准备工作

| 需要什么 | 用途 | 大小 |
|---|---|---|
| `dataset_jsons.zip`（问答 json） | 生成 `merge.jsonl`、S0、本文第 7 节的 L2 | 0.16 GB（解压后约 1.4 GB） |
| `dataset_processed_features_and_gt.zip` | 运行官方脚本（碰撞检测要读真值框和位姿） | 22.07 GB |
| `dmstrack` 环境（`torch`、`cv2`、`AB3DMOT`、`opencood`） | 运行官方脚本 | 见 DMSTrack 的 `docs/SETUP.md` 第 1–4 步 |

下载和解压方法见 [`data_interface.md`](data_interface.md) 第 1.1 节。本文的代码只需要 numpy 和第一个 zip。

---

## 3. 怎么运行

在仓库根目录执行：

```bash
python -m smallgot.eval.s0                                   # S0 预测 → results/s0/test_predictions.jsonl
python -m smallgot.eval.merge --results results --out runs/eval \
    --nodes q1 q2 q3 q4 q5 q6 q7 q8 q9                       # 所有模型 + 真值的 merge.jsonl
python -m pytest -q tests/test_sentences.py tests/test_merge.py tests/test_s0.py   # 单元测试（不需要数据）
```

其他用法：

```bash
python -m smallgot.eval.merge --pred results/s1/seed0/test_predictions.jsonl --out runs/eval/s1/seed0   # 只处理一个文件
python -m smallgot.eval.merge --truth --out runs/eval/truth                                              # 只生成真值文件
```

- `--nodes` 默认只有 `q9`。预测文件里没有的节点会自动跳过（例如 S1 只有 Q9）。
- `--results` 会找到目录下所有 `test_predictions.jsonl`，同时生成真值文件。

**运行官方脚本**（参数照抄 `Data/LLaVA/scripts/v1_5/eval/eval_v2v4real_3d_grounding_nq9.sh`，以 Q9 为例）：

```bash
cd Data/LLaVA
python scripts/eval_v2v4real_3d_grounding.py \
    --simplified --multiple-output --max-num-answer-objects 3 \
    --qa-type-id 19 --num-future-waypoints 6 \
    --npy-save-path ../DMSTrack/V2V4Real/official_models/no_fusion_keep_all/npy \
    --answers-file ../../runs/eval/s3/seed0/merge_q9.jsonl
```

其他节点换成对应的 `--qa-type-id`，其余参数以各自的 `eval_v2v4real_3d_grounding_nq<k>.sh` 为准：

| 节点 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 |
|---|---|---|---|---|---|---|---|---|---|
| `--qa-type-id` | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
| 官方指标 | F1 | F1 | F1 | F1 | L2 | 准确率 | L2 | L1 | L2、碰撞率 |

---

## 4. 代码和输出

| 文件 | 内容 |
|---|---|
| [`smallgot/eval/sentences.py`](../smallgot/eval/sentences.py) | 9 个节点的答案 → 句子；坐标保留 1 位小数 |
| [`smallgot/eval/merge.py`](../smallgot/eval/merge.py) | 生成 `merge.jsonl`，并计算 Q9 的 L2 |
| [`smallgot/eval/s0.py`](../smallgot/eval/s0.py) | S0 匀速基线 |
| [`tests/test_sentences.py`](../tests/test_sentences.py)、[`test_merge.py`](../tests/test_merge.py)、[`test_s0.py`](../tests/test_s0.py) | 单元测试（26 个） |

**输出目录**（`runs/` 不在 git 里，随时可以重新生成）：

```
runs/eval/
├── truth/              merge_q1.jsonl … merge_q9.jsonl、l2_q9.json
├── s0/                 merge_q9.jsonl、l2_q9.json
├── s1/seed{0,1,2}/     merge_q9.jsonl、l2_q9.json
└── s3/seed{0,1,2}/     merge_q1.jsonl … merge_q9.jsonl、l2_q9.json
```

- `merge_q<k>.jsonl`：3,446 行，一行一个测试样本。
- `l2_q9.json`：Q9 的 L2，两种定义各一组（`official` 和 `point`，见第 8 节），每组有 `1s`、`2s`、`3s`、`avg`。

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
| 真值检查 | `outputs` = 标准答案，计算 Q9 L2 | 0.000 |
| 转换精度 | 用小模型定义重算 S1 / S3 的 Q9 L2，和 `results/*/test_metrics.json` 比较 | 6 次训练全部相差 ≤ 0.005 m（来自句子只保留 1 位小数） |
| S0 位置来源 | json 位姿算出的提问车位置 vs 问题文字 "I am CAV_k at (x, y)" | 最大差 0.05 m（四舍五入） |
| S0 时间步长 | 用 t + 5k 帧的位姿推出的轨迹 vs Q9 标签（2,906 个样本） | 最大差 0.05 m，确认 1 个航点 = 5 帧 = 0.5 s |

---

## 6. S0 匀速基线

**做法：** 不训练任何模型。用提问车在 t−1 和 t 两帧的位置算出每帧位移，假设未来 3 s 保持不变，外推出 6 个点（0.5 s … 3.0 s，即 5、10、…、30 帧）：

```
traj[k] = p(t) + 5·(k+1) · (p(t) − p(t−1)),   k = 0 … 5
```

- **位置来源：** 每条问答条目中的 `cav_ego_lidar_pose` 和 `cav_1_lidar_pose`（4×4 位姿），换算到 ego(t) 坐标：`T = inv(ego_pose(t)) @ asker_pose`。只需要问答 json，不需要 22 GB 的特征包。
- **时间步长：** 10 Hz（1 帧 = 0.1 s），已在数据上确认（见第 5 节）。
- **每个场景的第一帧**没有 t−1（9 个场景 × 2 辆提问车 = 18 个样本），按 `data_interface.md` 第 2 节的约定，t−1 用 t 帧代替，即外推为静止。
- 没有随机性，只跑一次。输出格式和 S1 / S3 的 `test_predictions.jsonl` 相同（只有 `q9`）。

---

## 7. 当前结果：Q9 L2（测试集，单位 m）

S1、S3 为 3 个种子（0、1、2）的均值 ± 标准差；S0 只跑一次。数字由 `merge.py` 从 `outputs` 句子算出（坐标为 1 位小数）。

**原文定义（官方评测脚本）：**

| 模型 | 1 s | 2 s | 3 s | 平均 |
|---|---|---|---|---|
| S0 | 0.63 | 1.20 | 1.92 | 1.25 |
| S1 | 1.80 ± 0.04 | 2.98 ± 0.05 | 4.22 ± 0.08 | 3.00 ± 0.06 |
| S3 | 1.05 ± 0.10 | 1.72 ± 0.18 | 2.41 ± 0.24 | 1.73 ± 0.17 |

**小模型定义（`smallgot/training/train.py`）：**

| 模型 | 1 s | 2 s | 3 s | 平均 |
|---|---|---|---|---|
| S0 | 0.86 | 2.11 | 3.80 | 2.26 |
| S1 | 2.40 ± 0.07 | 4.77 ± 0.08 | 7.38 ± 0.15 | 4.85 ± 0.09 |
| S3 | 1.38 ± 0.12 | 2.73 ± 0.32 | 4.17 ± 0.36 | 2.76 ± 0.26 |

---

## 8. 注意事项

**`merge.py` 输出的 L2 有两种定义：**

| | 原文的 L2 定义 | 小模型里的 L2 定义 |
|---|---|---|
| 出处 | 官方评测脚本 `eval_v2v4real_3d_grounding.py` 第 737–743 行 | `smallgot/training/train.py` 第 47 行（`L2_STEPS`） |
| `l2_q9.json` 中的键 | `official` | `point` |
| 1 s | 前 2 个航点（0.5 s、1.0 s）误差的平均 | 第 2 个航点（1.0 s）的误差 |
| 2 s | 前 4 个航点误差的平均 | 第 4 个航点（2.0 s）的误差 |
| 3 s | 全部 6 个航点误差的平均 | 第 6 个航点（3.0 s）的误差 |
| 平均 | 1 s、2 s、3 s 三个值的算术平均 | 同左 |

两种定义都是对 3,446 个测试样本取平均。

**其他：**

- 句子中的坐标保留 1 位小数，和标签一致，所以本文的 L2 和 `test_metrics.json` 中直接用浮点数算的结果有 ≤ 0.005 m 的差别。
- 官方脚本还没有运行，碰撞率和 Q1–Q8 的官方指标目前没有。

---

## 9. 待办

| 事项 | 需要什么 |
|---|---|
| 运行官方脚本：Q9 碰撞率，Q1–Q8 指标 | 22 GB 特征包 + `dmstrack` 环境（或请已有数据的组员代跑 `runs/eval/`） |
| 成本测量（假设 2）：参数量、训练时间、推理时间、通信数据量 | `results/*/config.json`、`metrics.jsonl`、`best.pt`；推理计时需要 torch |
| 结果表和可视化图 | 官方脚本结果 |
