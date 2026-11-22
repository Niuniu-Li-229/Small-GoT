# Data Interface (DRAFT — to be agreed at the kickoff meeting)

Contract between the data pipeline (Wanjing), models (Leijie), the experiment framework (Yuxi),
and evaluation (Chenni). The code version is [`smallgot/interface.py`](../smallgot/interface.py);
`validate_sample` / `validate_batch` check any sample or batch against it.
If this document and the code disagree, the code wins; update both together.

## Conventions

- **One sample** = one V2V4Real frame, seen from one asking CAV ("ego").
- **Coordinates:** the ego frame at the current timestep, in meters (x forward, y left).
  Boxes from the previous frame and from the other CAV are transformed into this frame too.
- **`N`** = number of detected boxes (current + previous frame, both CAVs). It varies per sample;
  `collate_samples` zero-pads it to the batch max.
- **`T = 6`** future waypoints, 0.5 s apart (3 s horizon).
- **Masks:** `*_valid` is `True` for real entries and `False` for padding or missing labels.
- **Split:** the official train/test split; a validation set is carved out of train.

## Inputs (identical for S1 and S3–S5; S2 drops the other CAV)

| Field | Shape | Type | Meaning |
|---|---|---|---|
| `obj_feats` | `[N, 8]` | float | `x, y, z, l, w, h, sin_yaw, cos_yaw` |
| `obj_frame` | `[N]` | long | 0 = current frame t, 1 = previous frame t-1 |
| `obj_source` | `[N]` | long | detected by: 0 = ego CAV, 1 = other CAV |
| `obj_class` | `[N]` | long | object class id (class set TBD) |
| `obj_valid` | `[N]` | bool | real box vs padding |
| `ego_state` | `[6]` | float | `x_prev, y_prev, sin_dyaw, cos_dyaw, vx, vy` |
| `cav_state` | `[4]` | float | other CAV pose: `x, y, sin_yaw, cos_yaw` |
| `cav_plan` | `[6, 2]` | float | planned waypoints shared by the other CAV |
| `cav_valid` | `[]` | bool | False if there is no other CAV |
| `ego_ref_plan` | `[6, 2]` | float | **optional / open question 1**, unused by default |

## Labels (parsed from the V2V-GoT-QA answers)

| Field | Shape | Type | Node / metric |
|---|---|---|---|
| `obj_label_valid` | `[N]` | bool | boxes that carry Q1–Q4 labels |
| `q1_visible` | `[N]` | float 0/1 | Q1 visible notable objects (F1) |
| `q2_occluding` | `[N]` | float 0/1 | Q2 occluding objects (F1) |
| `q3_invisible` | `[N]` | float 0/1 | Q3 invisible notable objects (F1) |
| `q4_notable` | `[N]` | float 0/1 | Q4 overall notable objects (F1) |
| `q5_traj`, `q5_motion`, `q5_valid` | `[N,6,2]`, `[N]`, `[N]` | float, long, bool | Q5 prediction by perception (L2) |
| `q6_notable`, `q6_motion`, `q6_traj`, `q6_valid` | `[]`, `[]`, `[6,2]`, `[]` | float, long, float, bool | Q6 prediction by planning (accuracy) |
| `q7_traj`, `q7_motion`, `q7_valid` | `[N,6,2]`, `[N]`, `[N]` | float, long, bool | Q7 overall prediction (L2) |
| `q8_speed`, `q8_steer` | `[]`, `[]` | long | Q8 suggested action (L1 on class indices) |
| `q9_traj` | `[6, 2]` | float | Q9 suggested trajectory (L2, collision rate) |

Class indices:
- **Motion:** 0 forward, 1 left, 2 right, 3 stationary.
- **Speed:** 0 fast, 1 moderate, 2 slow, 3 very slow, 4 stop.
- **Steering:** 0 left, 1 slightly left, 2 straight, 3 slightly right, 4 right.

## Metadata (Python lists in a batch)

`sample_id`, `scene_id`, `frame_id`, `ego_cav_id`. These map model outputs back to the QA entries
for the official evaluation scripts.

## Model output (to be agreed with Chenni)

Each model returns a dict with the same keys as the labels it predicts (for example, S1 returns only
`q9_traj`). Predictions are exported together with `sample_id`, and Chenni's converter turns them
into the official answer format.

## Open questions for the meeting

1. **Ego reference plan / Q9 leakage.** The Q1/Q3/Q4 questions include the ego's "planned future
   trajectory". If it comes from the ground-truth future, it is nearly the Q9 answer and must not be
   a model input. Where does it come from? Q1/Q3 notable objects are defined relative to it.
2. **Matching answers to boxes.** QA answers list objects by coordinates (`a car at [x, y]`), not by
   ID. The parser must match them to detection boxes (nearest neighbour within a threshold, or
   Hungarian matching) and store a 0/1 label per box. What fraction of answer objects has no
   matching box? Those objects cannot be predicted.
3. **Per-CAV detections.** Does the 22.1 GB feature package contain each CAV's own detection
   results, or only fused features? `obj_source` depends on this.
4. **Frame interval** between t-1 and t: confirm from the data; do not assume.
5. **Object classes** present in V2V4Real (sets `NUM_OBJ_CLASSES`).
6. **Temporal association:** are t-1 boxes linked to t boxes (track IDs)? If not, they stay as
   independent tokens and the encoder learns the association.
7. **Coordinate frame and axes of the QA text.** In the V2V-GoT figures, CAV_1 asks while CAV_EGO
   sits at (0, 0), so QA coordinates may be in the CAV_EGO frame, not the asking CAV's frame.
   The V2V-LLM appendix says x = forward, **y = right**; this draft says y = left. Confirm on real
   samples; exported predictions must be converted back to the frame the evaluation scripts expect.
8. **Reference trajectory source.** V2V-LLM states the Q4 reference trajectory is taken from the
   ground-truth future trajectory; V2V-GoT's Q1/Q3/Q4 appear to follow it. If confirmed,
   `ego_ref_plan` stays unused (it would leak the Q9 answer).
9. **`obj_label_valid` meaning.** Models assume it marks every current-frame real box (labels are
   0/1 on all of them). It is used only in losses and teacher forcing, never at inference.
10. **Other CAV as a box.** Q7 answers can list the other CAV as an object. Is the other CAV
    present among the ego's detection boxes, and can the parser tell which box it is?
