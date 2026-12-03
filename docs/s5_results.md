# S5 (simplified prediction graph): results and notes

> Owner: Yuxi | Last updated: 2026-12-02 | Branch: `feature/s5`
>
> This document covers how S5 is implemented, its test results, the statistical comparison with S3, and an explanation of the result.
> Data formats follow [`data_interface.md`](data_interface.md), the model and the S3 results follow [`model_results.md`](model_results.md), and the evaluation pipeline follows `docs/evaluation.md` (branch `feature/eval`). They are not repeated here.

---

## 0. Summary

| Item | Finding |
|---|---|
| What S5 is | The paper's Fig. 4c: the 3 trained S3 models, tested with Q6 and Q7 skipped and Q5's answer passed to Q8. No retraining |
| S5 result | Test Q9 L2 avg **2.759 ± 0.266 m**, against 2.761 ± 0.263 m for S3; Q8 L1 0.241 vs 0.242 |
| S3 vs S5 | **No measurable difference**: 0.003 m, 95% CI [−0.002, 0.010], p = 0.32 (scenario bootstrap) |
| Agreement with the paper | **No.** In the paper, Fig. 4c is clearly worse (Q9 L2 2.62 → 3.24 m, collision rate 1.83% → 2.17%) |
| Main reasons | ① In the data, Q7's answer is **identical to Q5's in 100% of samples**; ② our Q8 gets its object information mainly from the shared encoder, not from the answer passed along the graph; ③ the other CAV's plan is an encoder input, so S5 does not remove that information |
| Effect on H3 | In our setup S5 **does not support** H3 ("planning-aware prediction matters more than occlusion-aware perception"). Whether H3 holds now depends on S4 |
| Further finding | S3's Q8 head is clearly underperforming: a 4-threshold rule on `own_plan` gets 99.2% speed accuracy, while Q8 gets 82%. With a correct Q8, S3's Q9 L2 would drop from 2.76 m to 2.27 m (Section 5) |
| Still missing | Collision rate and the official Q8 L1 (official script); occluded / non-occluded results (occlusion grouping) |

---

## 1. How S5 works

**Consistent with the paper and the team plan:** the paper (Sec. V-C-2) uses the same V2V-GoT model and only switches to the simplified prediction graph (Fig. 4c) at test time. The plan says the same: "no retraining; test each of the 3 S3 seeds directly".

| | S3 (Fig. 4a, full graph) | S5 (Fig. 4c, simplified prediction graph) |
|---|---|---|
| Q1–Q5 | unchanged | unchanged (outputs bit-identical to S3) |
| Q6, Q7 | computed | **skipped** |
| Q8's object input | Q7's answer | **Q5's answer** |
| Q9 | ← Q8 | ← Q8 |
| Weights | `results/s3/seed{0,1,2}/best.pt` | **the same weights** |

- Q5 and Q7 answers have exactly the same format (for each object selected by Q4: motion one-hot + 3 s position). So Q5's answer fits directly into the slot where Q8 used to receive Q7's answer, and the Q8 head is unchanged.
- The leak rules still hold, covered by unit tests: Q9 depends on `own_plan` only through the Q8 class, and test-time outputs never read labels.

**Implementation check:** with the same loading code and the graph set back to full (`--graph full`), all 3 seeds reproduce the committed S3 Q9 L2 and Q8 accuracy **exactly** (2.551 / 3.057 / 2.675 m). S5 also gives bit-identical results on CPU and on the Mac GPU (MPS).

---

## 2. Main results (test split, 3 seeds: 0, 1, 2)

| | Q9 L2 1 s | 2 s | 3 s | **avg** | Q8 speed acc | Q8 steer acc | Q8 L1 |
|---|---|---|---|---|---|---|---|
| S3 | 1.384 ± 0.118 | 2.726 ± 0.318 | 4.174 ± 0.362 | **2.761 ± 0.263** | 82.1 ± 3.0% | 95.4 ± 0.8% | 0.242 ± 0.038* |
| S5 | 1.383 ± 0.118 | 2.723 ± 0.320 | 4.170 ± 0.366 | **2.759 ± 0.266** | 82.2 ± 3.1% | 95.5 ± 0.6% | 0.241 ± 0.039 |

\* `results/s3/` has no Q8 L1. These values were re-measured from the same S3 models (0.201 / 0.276 / 0.247 per seed).

- Q9 L2 avg per seed: S3 = 2.551 / 3.057 / 2.675, S5 = 2.546 / 3.056 / 2.673.
- **Q8 L1** follows the paper's definition: per sample, |speed index error| + |steering index error|, averaged over samples. The paper's example (output fast, slightly left; truth very slow, right; L1 = |0−3| + |1−4| = 6) is a unit test.
- ⚠️ Our Q8 L1 (about 0.24) is about 3× the paper's (0.0876); see Section 5 for why. The official number comes from the official script. Until it has run, don't compare our Q8 L1 directly with the paper's.

**Against the paper's Table II:**

| | Q8 L1 | Q9 L2 (m) | Collision rate |
|---|---|---|---|
| Paper: full → simplified prediction | 0.0876 → 0.0900 (+3%) | 2.62 → 3.24 (+24%) | 1.83% → 2.17% |
| Ours: S3 → S5 | 0.242 → 0.241 (no change) | 2.761 → 2.759 (no change) | not measured yet |

## 3. Statistical tests (S3 − S5, Q9 L2 avg)

Same method as `model_results.md` Section 2 (`smallgot.training.compare`). Full output: [`results/s3_vs_s5.txt`](../results/s3_vs_s5.txt).

| Test | Result | Note |
|---|---|---|
| **Primary:** paired per sample, bootstrap over the 9 test scenarios (10,000 reps) | 0.003 m, 95% CI [−0.002, 0.010], p = 0.32 | The CI contains 0: no difference |
| Robustness: without the scenario with the largest difference (scenario 1) | 0.001 m, 95% CI [−0.002, 0.007], p = 0.71 | Same conclusion |
| Sign test over scenarios | S5 better in 3 of 9, p = 0.51 | — |
| Per-sample Wilcoxon signed-rank | p ≈ 10⁻¹⁷ | Assumes independent samples, so the p-value is far too small; the difference is millimetres and has no practical meaning |
| Seed-level exact permutation (3 vs 3) | p = 0.70 | — |

**Per test scenario (mean over 3 seeds):** no scenario differs by more than 0.03 m.

| Scenario | Samples | S3 | S5 | Difference |
|---|---|---|---|---|
| 0 | 234 | 2.353 | 2.354 | −0.001 |
| 1 | 168 | 5.454 | 5.423 | +0.031 |
| 2 | 228 | 2.608 | 2.613 | −0.005 |
| 3 | 336 | 4.390 | 4.367 | +0.023 |
| 4 | 300 | 0.967 | 0.967 | −0.000 |
| 5 | 560 | 3.178 | 3.178 | +0.000 |
| 6 | 548 | 1.994 | 1.998 | −0.004 |
| 7 | 382 | 6.659 | 6.660 | −0.001 |
| 8 | 690 | 0.394 | 0.394 | −0.000 |

The plan says "no conclusion when the gap between two groups is smaller than the standard deviation". The S3–S5 gap (0.003 m) is far smaller than the seed-to-seed standard deviation (about 0.26 m). So the conclusion is **no measurable difference**, not "S5 is better".

---

## 4. Why S5 equals S3 (measured)

### 4.1 In the data, Q7's answer is Q5's answer

A direct comparison of the Q5 (`qa_type_id` 15) and Q7 (17) answer text in the raw json:

| Split | Q7 answer = Q5 answer (exact text) | Other CAV notable in Q6 |
|---|---|---|
| Train | 12,290 / 12,290 (100%) | 33.8% |
| Test | 3,446 / 3,446 (100%) | 37.5% |

- Q7 is meant to be "Q5's prediction merged with Q6 (the other CAV's plan)". In this data Q7's answer never changes, even when the other CAV is notable. The Q7 question does contain the Q6 context (for example `CAV_EGO is at (0.0,0.0) moving forward. Its planned future trajectory is [...]`), but the answer just repeats Q5. One possible reason is that the other CAV never appears in the Q4 / Q5 object lists, so there is no object to replace. We have not checked this further.
- **Direct effect on S5:** during training, Q8 receives the true answers, and true Q7 = true Q5. So in training, "Q7's answer" and "Q5's answer" were the same input. Swapping Q7 for Q5 leaves only the difference between two heads' prediction errors at test time.
- `data_interface.md` Section 6.1 says Q7 is "the same as Q5", meaning the format; it doesn't say the content is also identical. Worth adding. This also affects the official Q5 and Q7 metrics, which share the same ground truth.

### 4.2 Our Q8 relies mainly on the shared encoder

This was already measured (`model_results.md` Section 3.2): removing Q7's answer from Q8's input entirely at test time leaves S3's Q8 accuracy and Q9 L2 unchanged (82.1% → 82.8%, 2.76 → 2.71 m). If Q8 doesn't depend on that input, replacing it with Q5's answer can't matter either. The reason is that Q8 reads the shared encoder's scene representation directly, and that already contains every detected object.

### 4.3 S5 does not remove the other CAV's plan

In our model, `other_cav_plan` (the other CAV's shared planned trajectory) is a shared encoder input (`data_interface.md` Section 4.1; the plan specifies the same inputs for S1–S5). So every head, Q8 included, can read it through the scene representation. S5 removes **the Q6 and Q7 heads**, not the planning **information**. S5 therefore can't answer "is the other CAV's plan useful".

### 4.4 Why the paper sees a difference (speculation, not verified)

In the paper, Fig. 4c's Q8 L1 gets only 3% worse (0.0876 → 0.0900), almost unchanged like ours, yet Q9 L2 gets 24% worse. In Fig. 4, Q9 only receives Q8's answer, so a small Q8 change causing a large Q9 change is hard to explain, and the paper doesn't explain it. Possible explanations:

- The LLM's Q7 **outputs** are better than its Q5 outputs (Table II: Q7 L2 7.61 m, Q5 L2 8.05 m), because the Q7 question contains Q5's answer as context;
- the LLM's Q9 may be sensitive to the exact context text;
- the paper reports a single run with no seeds or significance test, so part of the gap may be run-to-run variation.

These are guesses and shouldn't be written as findings in the report.

---

## 5. Further finding: S3's Q8 head underperforms (measured)

While checking S5, we found that Q8 performs well below what its inputs allow. This doesn't affect the "S5 = S3" result in Section 3, but it affects how the result is interpreted, and it will affect S4.

### 5.1 Q8's speed label is almost a fixed function of `own_plan`

The paper says the Q8 labels come from thresholds on "the average difference between consecutive waypoint coordinates" of the true trajectory, and `own_plan` is the true trajectory. We computed the mean step length (metres per 0.5 s) from the asker's current position through the 6 waypoints and fitted 4 thresholds on the training set:

| Speed class | stop | very slow | slow | moderate | fast |
|---|---|---|---|---|---|
| Mean step (m per 0.5 s) | < 0.11 | 0.11–2 | 2–4 | 4–8 | > 8 |

| | Q8 speed accuracy (test) |
|---|---|
| The 4-threshold rule above (`own_plan` only) | **99.2%** (train 99.0%) |
| S3's Q8 head (`own_plan` is one of its inputs) | 79–85% (82.1% average) |

The thresholds correspond to about 0.2 / 4 / 8 / 16 m/s, which fits the paper's description of "heuristic threshold values".

### 5.2 Q8's errors cost Q9 about 0.5 m

We tested the S3 models with the **true Q8 class** passed to Q9, everything else unchanged:

| Q9 L2 avg (m) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| With the model's own Q8 (reported S3) | 2.551 | 3.057 | 2.675 | 2.76 ± 0.26 |
| With the true Q8 class | 2.204 | 2.316 | 2.275 | **2.27 ± 0.06** |

- With a correct Q8, S3 would beat the paper's V2V-GoT (2.62 m).
- **Most of S3's seed-to-seed spread comes from Q8.** Seed 1 has the worst Q8 (79%) and the worst Q9. With the true Q8, the three seeds are within 0.11 m of each other.
- The paper's Q8 L1 (0.0876) is about 3× smaller than ours (0.24), which fits "the paper's Q8 is nearly always right and ours isn't".

### 5.3 Possible causes (none verified yet)

1. **Loss imbalance (most likely):** every node's loss weight is 1.0, but the Q5 and Q7 losses are about 8–9 (L2 in metres) while Q8's is about 0.46, so training is dominated by Q5/Q7 regression. The comment on `S3Config.loss_weights` says "start equal, tune on validation", but the weights have not been tuned.
2. **The `own_plan` embedding is shared by 6 heads:** `plan_embed` is a single layer whose gradients come mostly from the large Q5/Q7 losses.
3. **Model selection uses Q9 only:** the best epoch is chosen by validation Q9 L2, not Q8.

### 5.4 Caveats

- A near-perfect Q8 works precisely because `own_plan` equals the true future trajectory (`model_results.md` Section 3.1). The paper does the same, so improving Q8 is faithful to the paper. But S3's advantage over S1 would then come even more from this, and the report must say so.
- S3 is the project's main result. Whether to tune the loss weights and retrain S3 is a group decision. If S3 is retrained, S5 must be re-run on the new S3 models (about 1 minute), and S4 should use the same training setup as S3.

---

## 6. What's still missing

| Metric / result | Status | Needs |
|---|---|---|
| Q9 L2 (full test set) | ✅ Sections 2–3 | — |
| Q8 L1 | ⚠️ Only our own version, computed from the paper's example | Official evaluation script |
| Collision rate | ⏳ None | Official evaluation script (needs the 22 GB feature package and the `dmstrack` environment; Yuxi's machine already has the feature package) |
| Occluded / non-occluded results | ⏳ None | Occlusion grouping definition (`data_interface.md` only lists the visibility files `NNNN_gt_object_id_{visible,invisible}_to_{ego,1}.npy`; an "occluded sample" is not defined yet) |


---

## 7. Code (branch `feature/s5`)

| File | Change |
|---|---|
| [`smallgot/models/config.py`](../smallgot/models/config.py) | New `S3Config.graph`: `"full"` (default, S3) or `"simplified_prediction"` (S5). `"simplified_perception"` (S4) is not implemented yet |
| [`smallgot/models/small_got.py`](../smallgot/models/small_got.py) | With `graph="simplified_prediction"`, Q6 and Q7 are skipped, Q8 reads Q5's answer, and Q6/Q7 have no loss. Every graph builds the same modules, so S3's `best.pt` loads directly. The full graph's computation is unchanged |
| [`smallgot/models/answers.py`](../smallgot/models/answers.py) | Nodes the graph skips (Q6, Q7 in S5) are not exported |
| [`smallgot/training/train.py`](../smallgot/training/train.py) | `evaluate()` adds Q8 L1. `train()` refuses the S5 graph (S5 is never trained) |
| [`smallgot/training/compare.py`](../smallgot/training/compare.py) | New `--pair A B` to compare any two experiments (by name or path). The default is still S1 vs S3, and its output is byte-for-byte identical to `results/s1_vs_s3.txt` (checked with `diff`) |
| [`smallgot/training/s5.py`](../smallgot/training/s5.py) (new) | Loads the S3 models, switches to the simplified prediction graph, tests each seed and saves the results |
| `tests/` | 11 new unit tests (`test_s5.py`, `test_small_got.py` and others): S5 skips Q6/Q7, Q1–Q5 are bit-identical to S3, Q8 reads Q5 and not Q6/Q7, the leak rules, the answer structure, the paper's Q8 L1 example, and checkpoint loading. All 71 tests pass |

> ⚠️ This branch changes the model and training code (`small_got.py`, `answers.py`, `train.py` and `compare.py`). Every change keeps the default behaviour (S3 reproduces exactly, and the S1 vs S3 report is byte-for-byte identical). The model code should be reviewed before merging.

**Reproduce** (from the repo root):

```bash
python -m pytest -q                                                 # unit tests (no real data needed)
python -m smallgot.training.s5                                      # S5: tests the 3 seeds in results/s3, about 40 s
python -m smallgot.training.s5 --graph full --out runs/s3_check     # check: the full graph should reproduce S3
python -m smallgot.training.compare --pair results/s3 results/s5    # summary and statistical tests in Sections 2-3
```

- `--device` defaults to `auto` (cuda → mps → cpu). On macOS 14, torch 2.15's MPS crashes on any linear layer, so add `--device cpu` there. After upgrading macOS, MPS works and gives results bit-identical to CPU.
- `s5.py` writes to `runs/s5/` by default. The results in this document are copied to [`results/s5/`](../results/s5/).

**Output per seed** (`results/s5/seed<k>/`; the same files as a training run, so `compare` reads them directly):

| File | Contents |
|---|---|
| `config.json` | Model config (`graph = simplified_prediction`), source checkpoint, parameter count (844,333, same as S3), device |
| `test_metrics.json` | Test Q9 L2 (1 / 2 / 3 s, avg), Q8 accuracy and L1, per-node losses (no Q6, Q7) |
| `test_predictions.jsonl` | One line per test sample, format as in `model_results.md` Section 4, but without `q6` and `q7` |

---

## 8. Suggested content for the report

1. **Result:** S5 shows no measurable difference from S3 (Q9 L2 2.759 vs 2.761 m, p = 0.32), unlike the clear degradation of the paper's Fig. 4c.
2. **Explanation (all measured):** in the data, Q7's answers are identical to Q5's; our Q8 gets its object information mainly from the shared encoder, and removing the Q7 → Q8 link doesn't affect S3; the other CAV's plan is an encoder input, which S5 doesn't remove.
3. **On H3:** in our setup S5 does not support H3. That is not the same as "planning-aware prediction is useless": S5 changes the graph only at test time, the encoder was still trained with Q6/Q7 supervision, and the other CAV's plan is still in the input.
4. **Limitation (Section 5):** S3's Q8 head doesn't make full use of `own_plan`, leaving about 0.5 m of Q9 improvement. If the group decides to improve and retrain S3, S5 must be re-run and the numbers above will change.
