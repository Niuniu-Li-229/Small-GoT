# Small-GoT 数据接口

> 负责人：Wanjing ｜ 状态：草稿，待组员确认 ｜ 最后更新：2026-11-23
>
> 本文所有数据事实都已在真实数据上验证（测试集和训练集都查过），任何人都可以复现：
> ```
> python3 -I tools/check_data.py   --split test    # 时间步长、坐标系、覆盖率、泄露
> python3 -I tools/check_labels.py --split test    # 标签格式、位置来源、编码、y 轴方向
> ```
> （`--split train` 检查训练集。只需要 numpy，只读 `Data/`，不写任何文件。）
>
> 模型结构按 proposal：一个小型共享编码器 + 9 个输出头，**一次前向（one pass）**完成全部 9 个节点，含义见第 5 节。

---

## 0. 一页总结（先看这里）

| 事项 | 结论 |
|---|---|
| 数据是否齐全 | ✅ 每辆车各自的检测框、9 个节点的标签、真值、官方评测脚本都在 |
| 时间步长 | **10 Hz**（1 帧 = 0.1 s）。Q9 的 6 个航点间隔 0.5 s = 5 帧，最远 3 s = 30 帧 |
| 坐标系 | **所有检测框和所有标签都在当前帧的 ego 坐标系里**，包括 CAV1 提问的样本 |
| 上一帧（t−1） | 检测框存在 **t−1 帧的 ego 坐标系**里，**必须转换**到 t 帧（代码已处理；已用"静止物体"验证，见第 3 节） |
| ⚠️ 最重要的规则 | **提问车自己的规划轨迹 = Q9 的标准答案**（100% 相同）。只能给 Q1/Q3/Q4/Q5/Q7/Q8 头，**不能进编码器** |
| Q4 | 标签 **100% 等于 Q1 ∪ Q3**，规则合并在标签层面完全精确 |
| 类别不平衡 | 转向 "straight" 约占 90%；测试集里 "stop" 占 37%（训练集只占 9%） |

---

## 1. 下载数据与数据位置

### 1.1 下载（每人一次）

`Data/` 不在 git 里（太大，已被 `.gitignore` 忽略），每个人需要自己下载。`Data/` 由两部分组成：原文作者的**代码仓库**（提供目录结构和官方评测脚本）+ Hugging Face 上的**两个数据 zip**。

**只需要下载下面两个 zip**（来源：<https://huggingface.co/datasets/eddyhkchiu/V2V-GoT-QA/tree/main>，许可证 Apache-2.0）：

| 文件 | 大小 | 内容 | 需要？ |
|---|---|---|---|
| `dataset_processed_features_and_gt.zip` | 22.07 GB | 每辆车的检测框、位姿、真值（还有我们用不到的点云和 LLM 特征） | ✅ |
| `dataset_jsons.zip` | 0.16 GB | 9 个节点的问答（标签） | ✅ |
| `model_ckpt.zip` | 39.50 GB | 原文 7B 模型的权重 | ❌ 不需要 |
| `model_ckpt_v2vllm_q1234_f1.zip` | 19.80 GB | V2V-LLM 的权重 | ❌ 不需要 |
| `dataset_jsons_v2vllm_q1234.zip` | 0.01 GB | V2V-LLM 的旧版问答 | ❌ 不需要 |

**步骤**（在 Small-GoT 仓库根目录执行）：

```bash
# 1. 把原文代码仓库克隆成 Data 文件夹（必须叫 Data，首字母大写）
git clone https://github.com/eddyhkchiu/V2V-GoT.git Data

# 2. 把上面两个 zip 下载到 Data/ 里（浏览器下载即可），然后解压
cd Data
unzip dataset_processed_features_and_gt.zip
unzip dataset_jsons.zip
cd ..

# 3. 验证：能跑通、且各项显示 OK 就说明放对了位置
python3 -I tools/check_data.py --split test
python3 -I tools/check_labels.py --split test
```

- **硬盘空间**：按 Wanjing 电脑上的情况估计，解压过程中需要约 50 GB（22 GB 的 zip + 解压后的内容）。解压完成并验证通过后，可以删除两个 zip 文件。
- 解压后的目录应与原文 README 描述的一致：`Data/DMSTrack/V2V4Real/official_models/no_fusion_keep_all/npy/...`。如果第 3 步报错找不到文件，基本都是目录放错了一层。

### 1.2 数据位置

所有路径相对于仓库根目录。

```
Data/DMSTrack/V2V4Real/official_models/
├── train_no_fusion_keep_all/npy/   ← 训练集（32 个场景）
└── no_fusion_keep_all/npy/         ← 测试集（9 个场景），官方评测也读这里
    ├── NNNN_gt.npy                       真值框 (M, 8, 3)，ego(t) 坐标
    ├── NNNN_gt_object_id.npy             真值物体 ID (M,)，跨帧一致
    ├── NNNN_gt_object_id_{visible,invisible}_to_{ego,1}.npy   可见性
    ├── ego/ 和 1/                        两辆车各自的文件
    │   ├── NNNN_pred.npy                 该车自己的检测框 (N, 8, 3)，已在 ego(t) 坐标
    │   ├── NNNN_pred_score.npy           置信度 (N,)，最低 0.20
    │   ├── NNNN_lidar_pose.npy           该车在世界坐标中的位姿 (4, 4)
    │   └── NNNN_transformation_matrix.npy  该车 → ego 的变换 (4, 4)
    └── co_llm/v2v4real_3d_grounding_qa_dataset_v2vgot.json   9 个节点的问答（标签）
```

- `NNNN` = `global_timestamp_index`（4 位数字）。
- "no_fusion_keep_all" 是**数据来源**（每辆车各自检测、不融合、保留所有框），不是实验基线。
- S4 用的简化感知图标签在同一目录下的 `..._v2vgot_simplified_perception.json`。

**位姿换算**（和 opencood 的 `x1_to_x2` 约定相同）：从 A 坐标系到 B 坐标系的变换为 `T_A→B = inv(pose_B) @ pose_A`。

---

## 2. 什么是"一个样本"

**一个样本 = (场景, 帧 t, 提问车)**。每一帧有两个样本：自车（`ego`）提问一次，CAV1（`1`）提问一次。每个样本有 9 个节点的标签。

| | 场景数 | 帧数 | 样本数 | 问答条数（×9） |
|---|---|---|---|---|
| 训练 | 32 | 6,145 | 12,290 | 110,610 |
| 测试 | 9 | 1,723 | 3,446 | 31,014 |

- 每个场景的最后 30 帧没有问答，因为它们没有完整的 3 s 未来。
- 每个场景的第一帧没有 t−1（训练集 32 帧，测试集 9 帧）。处理方式：用 t 帧复制一份作为 t−1，并设 `has_prev = False`。
- **验证集：** 从官方训练集中**按场景**划出 4 个场景：**`VAL_SCENARIOS = [1, 17, 20, 24]`**（1,678 个样本，占训练数据 13.7%），定义在 `smallgot/data/dataset.py`，所有人共用。不能按帧随机划分，否则相邻帧几乎一样，会泄露。
  - 选法（可用 `python3 -I tools/pick_val_scenarios.py` 复现）：固定种子随机抽 2000 组"4 个场景"，保留样本占比 10–15% 的组合，从中选速度和转向分布最接近整个训练集的一组。验证集速度分布 45/33/6/7/10%，整个训练集 40/33/10/7/9%。
  - 没有直接用随机抽到的第一组，是因为那一组会把训练集里一半的 stop 样本拿走，而 stop 占测试集的 37%。

| 划分 | 场景 | 样本数 |
|---|---|---|
| train | 官方训练集去掉上面 4 个场景（28 个） | 10,612 |
| val | `[1, 17, 20, 24]` | 1,678 |
| test | 官方测试集（9 个） | 3,446 |

---

## 3. 坐标约定

- **所有位置都在当前帧 t 的 ego 坐标系里**，单位米。**x 指向 ego 车头前方，y 指向 ego 车的右侧**（已验证：Q8 转向为 left 的样本，Q9 轨迹终点的 y 为负，训练集平均 −12.3 m；与评测脚本第 579–580 行的注释一致）。注意这和常见的"y 朝左"相反，计算朝向角或判断左右转时不要弄反。
- **上一帧的检测框**原本存在 t−1 帧的 ego 坐标系里，Dataset 已经统一转换到 ego(t)。验证方法：取 Q5 标注为"静止"的物体，在 ego 移动的帧里，不转换时的位移等于 ego 自己的移动量（测试集 1.05 m），转换后只剩 0.12 m。转换后，前后两帧的位移就是物体在 0.1 s 内的**真实运动**。
  - 注意：不能用"所有物体转换后位移变小"来判断对错。和 ego 同速行驶的车在不转换时看起来不动，转换后反而有约 2 m 的位移，这是正确的。
- CAV1 提问时，问题里写的是 "I am CAV_1 at (x, y)"，它的位置也是 ego 坐标；所有标签同样是 ego 坐标（已验证：CAV1 提问时 Q9 答案与 `future_trajectory_str_in_ego` 100% 相同）。
- 模型内部可以自行转换到提问车自己的坐标系（可能更容易学），但**交给评测之前必须转回 ego(t) 坐标**。

---

## 4. 模型输入

### 4.1 共享编码器的输入（S1–S5 全部相同；S2 去掉 CAV1 相关内容）

| 字段 | 形状 | 说明 |
|---|---|---|
| `det_boxes` | `[2, N_MAX, 7]` | 两帧（下标 0 = t−1，1 = t）的检测框 `[x, y, z, l, w, h, yaw]`，由 8 个角点换算，**都在 ego(t) 坐标** |
| `det_score` | `[2, N_MAX]` | 检测置信度 |
| `det_source` | `[2, N_MAX]` | 来源：0 = ego 检测到，1 = CAV1 检测到 |
| `det_mask` | `[2, N_MAX]` | True = 有效框，False = 补齐的空位 |
| `asker_id` | 标量 | 0 = ego 提问，1 = CAV1 提问 |
| `asker_state` | `[2, 3]` | 提问车在 t−1、t 两帧的 `[x, y, yaw]`（ego(t) 坐标），速度和朝向由它得出 |
| `has_prev` | 标量 | 是否有真正的 t−1 帧 |
| `other_cav_state` | `[2, 3]` | 另一辆 CAV 在 t−1、t 的 `[x, y, yaw]` |
| `other_cav_plan` | `[6, 2]` | **另一辆 CAV** 共享的规划轨迹（ego(t) 坐标），来源见下 |

- `N_MAX = 100`：每帧两辆车的检测框合在一起。实测每辆车每帧最多 44 个，合计最多 88 个。
- `other_cav_plan` 的来源：同一帧中**另一辆车提问时**的 `future_trajectory_str_in_ego`。已验证它和 Q6 问题文本里写的规划 100% 一致。
- 置信度不做阈值过滤（数据本身已在 0.20 截断），把分数作为特征交给模型。

### 4.2 只给特定头的输入

| 字段 | 形状 | 说明 |
|---|---|---|
| `own_plan` | `[6, 2]` | **提问车自己的规划轨迹**（`future_trajectory_str_in_ego`）。**等于 Q9 标准答案。只能给 Q1/Q3/Q4/Q5/Q7/Q8 头** |

---

## 5. 节点连接（按 proposal）

### "一次前向（one pass）"是什么意思

原文的 LLM 一次只能回答一个问题，所以 9 个节点要**问 9 次**：先问 Q1，把答案写进 Q2 的问题文字里再问 Q2，依此类推。9 次用的是同一个模型，只是问题不同。

我们的小模型把这 9 次合并成**一次计算**：

1. 场景（检测框等）只经过**共享编码器一次**，得到场景特征 F。9 个问题看的是同一个场景，没必要算 9 遍。
2. 9 个输出头**仍然按图的顺序依次计算**：Q1 → Q2 → … → Q9。上游头的答案作为下游头的额外输入，和原文"把上一个答案写进下一个问题"作用相同。
3. 输入一个样本，一次计算就得到 9 个节点的全部输出。这就是 proposal 假设 2 说的"a plan can be generated with a single forward pass"。

所以"一次前向"**并不是跳过中间步骤**。GoT 的核心（9 个子问题、每个都有监督、答案沿图传递）全部保留，省掉的只是重复的编码计算。

和原文唯一需要注意的差别：原文每个问题的输入文字不同（例如 Q8 的问题里有提问车自己的规划，Q9 的没有），而我们的编码器是所有头共用的。所以**原文只出现在某些问题里的信息，不能放进共享编码器，只能给对应的头**。这就是下面规则 1 的来源。

### 连接图

```
共享输入（第 4.1 节）→ 共享编码器 → 场景特征 F（不含 own_plan）

Q1 头 ← F + own_plan
Q2 头 ← F
Q3 头 ← F + own_plan + Q2 答案
Q4 头 ← F + own_plan + Q1 答案 + Q3 答案
Q5 头 ← F + own_plan + Q4 答案
Q6 头 ← F + Q4 答案                    （other_cav_plan 已在 F 里）
Q7 头 ← F + own_plan + Q5 答案 + Q6 答案
Q8 头 ← F + own_plan + Q7 答案
Q9 头 ← F + Q8 答案                    ← 看不到 own_plan
```

哪个头能拿到 `own_plan`，是逐一对照原文数据中每个问题的文字决定的：原文的 Q2、Q6、Q9 问题里没有提问车自己的规划，其余六个有。

### 三条规则（必须遵守）

1. **`own_plan` 只给 Q1、Q3、Q4、Q5、Q7、Q8 头。** 不进共享编码器，也不给 Q2、Q6、Q9。
   *原因：* 共享编码器的输出所有头都能读到。如果 `own_plan` 进了编码器，Q9 头可以直接抄答案。
2. **头与头之间只传"答案"本身**（类别 one-hot、0/1 标记、坐标），**不传隐藏向量或原始 logits。** 训练时传真值答案，测试时传模型自己的预测（推荐编码方式见第 6.2 节）。
   *原因：* 连续数值可能把 `own_plan` 的精确信息夹带给下游。只传离散答案，Q8 能告诉 Q9 的就只有 25 种档位组合之一，和原文一致。
3. **S1 只用 F 和 Q9 头**，看不到 `own_plan`，对应原文的 V2V-LLM。S1 与 S3 唯一的区别是有没有 GoT 结构。

### 防泄露测试（Wanjing 写成单元测试，模型接入后运行）

- 只改 `own_plan`，其他输入不变：只要 Q8 预测的类别没变，Q9 的输出必须**逐位相同**。
- 结果合理性检查：如果 S3 的 Q9 平均 L2 接近 0，或者远好于原文的 2.62 m，先排查泄露。

### 剩余的"粗略泄露"（报告 Limitations 里说明）

Q8 的标签本身是从真值轨迹算出来的，所以 Q9 通过 Q8 档位间接得到了一点未来信息。**原文也一样**，我们保持一致是为了和原文可比。

---

## 6. 标签

### 6.1 每个节点的标签格式

所有物体类答案**最多 3 个物体**（原文 `sm3`），位置都是**真值框中心**（不是检测框），ego(t) 坐标。

| 节点 | 答案句式 | 解析后的标签 | 评测指标 |
|---|---|---|---|
| **Q1** 可见关键物体 | `There is a car at (X,Y) visible to you.` / `There is no notable object visible to you.` | `pos [3,2]`, `valid [3]` | F1 |
| **Q2** 遮挡物 | `There is a car at (X,Y) obstructing your view.` | 同上（每个样本都有 2–3 个） | F1 |
| **Q3** 不可见关键物体 | `There is a car at (X,Y) invisible to you.` / `There is no notable object invisible to you.` | 同上 | F1 |
| **Q4** 全部关键物体 | `There is a car at (X,Y).` / `There is no notable object.` | 同上；**= Q1 ∪ Q3（已验证 100%）** | F1 |
| **Q5** 按感知预测 | `There is a car at (X,Y) <动作>. The predicted future trajectory is [(X3,Y3)].` | `pos [3,2]`, `motion [3]`, `future_3s [3,2]`, `valid [3]` | L2 |
| **Q6** 按规划预测 | `CAV_k is at (X,Y) <动作>. Its planned future trajectory is [(X3,Y3)]. CAV_k is a notable object.`（或 `not notable`） | `notable` (0/1), `motion`, `pos [2]`, `future_3s [2]` | 准确率（只看 notable） |
| **Q7** 合并预测 | 与 Q5 相同 | 与 Q5 相同 | L2 |
| **Q8** 速度与转向 | `The suggested speed setting is: <速度>. The suggested steering setting is: <转向>.` | `speed` (0–4), `steer` (0–4) | L1 |
| **Q9** 建议轨迹 | `The suggested future trajectory is [(x1,y1),…,(x6,y6)].` | `traj [6,2]`（0.5 s … 3.0 s） | L2（1/2/3 s 和平均）、碰撞率 |

**编码表：**

| | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 运动类别（Q5/Q6/Q7） | moving forward | turning left | turning right | staying at the same location | — |
| 速度（Q8） | fast | moderate | slow | very slow | stop |
| 转向（Q8） | left | slightly left | straight | slightly right | right |

**解析要点：**

- Q5/Q6/Q7 的预测轨迹**只有 1 个点，是物体在第 3.0 s 的位置**（已用真值物体 ID 跟踪验证，误差中位数 0.04 m）。
- Q5/Q7 的运动类别可以直接读字段 `qa_sub_type`（每个物体一个值，编号同上表）。Q6 的运动类别是 `qa_sub_type[0]`。
- Q8 直接读字段 `suggested_speed_idx` 和 `suggested_steering_idx`（已核对：与文字 100% 一致）。`qa_sub_type = speed×5 + steer`。
- ⚠️ **Q6 在测试集有格式错误**：2,155 条写成了 `%s is a not notable object.`（训练集正常）。解析 notable 时**只判断是否包含 `is a notable` 或 `not notable`**，这和官方评测的判断方式完全一样。
- "no notable object" 的样本：`valid` 全为 False。

### 6.2 逐框标签（模型实际训练用）

模型是对每个检测框做判断，而标签给的是真值物体的位置，所以需要配对：

- 对 t 帧的每个检测框，如果它与某个标签物体的距离 **< 2 m**，则该框的标签为 1，否则为 0（字段 `labels['det_q1']` … `det_q7`，形状 `[N_MAX]`）。
- **不做一对一匹配**：两辆车经常检测到同一个物体，同一个标签物体附近可能有两个检测框，**两个都标为 1**。否则"同一个物体一个是一个不是"会让模型困惑。代价是测试时要**先去重**（见下面"测试时"）。
- 对 Q5/Q7，被标为 1 的框还带运动类别和 3 s 位置目标（`det_q5_motion`、`det_q5_future_3s`，取它最近的那个标签物体的值；负样本的运动类别为 −1）。
- 找不到检测框的标签物体（2 m 内没有任何检测框），统计结果如下。这些物体不参与逐框损失，但评测时仍按原样计入，不能从测试集删除。

  | | Q1 | Q2 | Q3 | Q4 / Q5 / Q7 |
  |---|---|---|---|---|
  | train | 1.3% | 1.9% | 1.8% | 1.3% |
  | val | 2.0% | 0.7% | 0.0% | 1.7% |
  | test | 0.7% | 1.9% | 0.4% | 0.6% |

**推荐的"答案"传递编码**（规则 2 的一种具体做法，供模型实现参考；可以换成别的形式，但必须是离散答案）：

| 上游答案 | 传给下游的形式 |
|---|---|
| Q1 / Q2 / Q3 / Q4 | 每个检测框一个 0/1 标记 `[N_MAX]` |
| Q5 / Q7 | 每个被选中的框：运动 one-hot (4) + 3 s 位置 (2) |
| Q6 | notable (1) + 运动 one-hot (4) + 3 s 位置 (2) |
| Q8 | 速度 one-hot (5) + 转向 one-hot (5) |

测试时：Q1–Q4 头对每个框输出概率。按概率从高到低选框，**跳过与已选框距离 < 2 m 的框（去重）**，最多选 3 个、且概率超过阈值，再转成 0/1 标记往下传。

---

## 7. 和官方评测的接口（参考信息，对应计划中的评测部分）

- 官方脚本：`Data/LLaVA/scripts/eval_v2v4real_3d_grounding.py`，每个节点一个启动脚本 `Data/LLaVA/scripts/v1_5/eval/eval_v2v4real_3d_grounding_nq{1..9}.sh`。
- 输入是一个 `merge.jsonl`：**每行 = 测试 json 中的原始样本 + 一个 `outputs` 字段**，内容是模型答案，**句式必须和第 6.1 节完全一样**。也就是说，要把模型的数字输出转回这些句子。
- 输出物体最多 3 个，位置保留 1 位小数（和标签一样）。
- 脚本依赖 `cv2`、`torch`、`AB3DMOT`、`opencood`，需要按 DMSTrack 的 `docs/SETUP.md` 第 1–4 步配置 `dmstrack` 环境。
- 碰撞检测用 t + 5·(i+1) 帧的真值框，所以测试集文件不能删改。

---

## 8. 需要注意的数据特点

1. **转向类别极不平衡**：straight 在训练集占 91%、测试集占 89%；测试集里没有 "left"。这意味着 Q8 只要永远猜 straight 就有约 90% 的转向准确率。Wanjing 会在数据统计里给出这个"多数类基线"的 Q8 L1，方便和模型结果对照。训练时类别权重可能有帮助，仅供参考。
2. **训练集和测试集速度分布不同**：

   | | fast | moderate | slow | very slow | stop |
   |---|---|---|---|---|---|
   | 训练 | 40% | 33% | 10% | 7% | 9% |
   | 测试 | 17% | 29% | 7% | 10% | **37%** |

   测试集车速中位数 3.0 m/s，训练集 14.0 m/s。这是官方划分本身的特点，我们按计划保留官方划分，但分析结果时要考虑（例如 S0 匀速外推在测试集可能表现偏好）。
3. **Q2 每个样本都有 2–3 个遮挡物**，没有"无遮挡物"的情况。
4. **S4 的结果解读要谨慎**（计划里已提到）：输入带来源标记，可见性基本已知。

---

## 9. 怎么用代码

```
smallgot/data/
├── geometry.py       坐标变换、角点 → 7 维框
├── qa_parser.py      9 种答案文字 → 数字标签
├── dataset.py        SmallGoTData：组装样本（只依赖 numpy）
└── torch_dataset.py  TorchSmallGoT：PyTorch 包装（唯一需要 torch 的文件）
```

```python
from smallgot.data import SmallGoTData
data = SmallGoTData("train")              # "train" / "val" / "test"
s2   = SmallGoTData("train", own_sensors_only=True)   # S2：只用提问车自己的检测
small = SmallGoTData("test", scenarios=[0, 1])        # 只取部分场景，调试用

x = data[0]
x["encoder"]["det_boxes"]     # (2, 100, 7)   → 共享编码器
x["head_only"]["own_plan"]    # (6, 2)        → 只给 Q1/Q3/Q4/Q5/Q7/Q8 头
x["labels"]["q9"]["traj"]     # (6, 2)        → Q9 标签
x["labels"]["det_q4"]         # (100,)        → 逐框标签
x["meta"]                     # 场景、帧号、提问车等，不是模型输入
data.raw_entries(0)           # 原始 json 条目，写 merge.jsonl 给官方评测时用

# 有 torch 的机器上：
from smallgot.data.torch_dataset import TorchSmallGoT
from torch.utils.data import DataLoader
loader = DataLoader(TorchSmallGoT("train"), batch_size=64, shuffle=True)
```

- 每个样本分成 `encoder` / `head_only` / `labels` / `meta` 四部分。`own_plan` **只在 `head_only` 里**，结构上就和编码器输入分开了。
- 依赖：`pip install -r requirements.txt`。数据核心只需要 numpy；`torch_dataset.py` 需要 torch。已在 Python 3.13 + numpy 2.5 + torch 2.15（Mac，Apple 芯片）上验证。有 GPU 的机器请按 PyTorch 官网的命令安装对应 CUDA 版本的 torch。
- 速度：用 `DataLoader` 单进程读完整个训练集（10,612 个样本）约 10 秒。**建议 `num_workers=0`**：实测在 Mac 上开 2 个进程反而更慢（验证集 1.3 秒 → 13.9 秒），因为每个进程启动时都要复制一份数据集。在 Linux 上表现可能不同。
- 所有张量都是 `float32` / `int64` / `bool`，没有 `float64`，可以直接 `.to("cuda")` 或 `.to("mps")`。
- 自检（两个脚本）：
  - `python3 -I tools/smoke_test_data.py --split test --all`：构造每个样本，检查形状、`own_plan` 不在编码器里、提问车位置和问题文字一致、S2 只剩自己的检测框等。只需要 numpy。
  - `python tools/smoke_test_torch.py --split val`：检查 `DataLoader` 组 batch、数据类型、搬到 GPU、多进程加载。需要 torch。

## 10. 待定事项

| 事项 | 谁 | 说明 |
|---|---|---|
| 原文表 II 的 F1 用的是哪个距离阈值（0.5/1/2/4 m） | Wanjing | 评测脚本四个阈值都输出，对照原文数字确定 |
| 防泄露单元测试 | Wanjing | 模型代码接入后运行（见第 5 节） |
| Q8 多数类基线 | Wanjing | 放进数据统计（见第 8 节） |
