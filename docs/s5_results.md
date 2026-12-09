# S5 (simplified prediction graph): results and notes

> Owner: Yuxi | Last updated: 2026-12-09 | Branch: `feature/s5`
>
> This document covers how S5 is implemented, its test results on the final S3 models, the statistical comparison with S3, and an explanation of the result.
> Data formats follow [`data_interface.md`](data_interface.md), the model and the S1 / S3 results follow [`model_results.md`](model_results.md), and the evaluation pipeline follows [`evaluation.md`](evaluation.md). They are not repeated here.
>
> **Every Q9 L2 here uses the official definition** (the V2V-GoT evaluation script: 1 s / 2 s / 3 s is the mean error over the first 2 / 4 / 6 waypoints, and "avg" is the mean of the three), in metres, over the 3,446 test samples. S3 and S5 are mean ± std over seeds 0, 1, 2.
>
> **Update (2026-12-09):** S5 was re-run on the final S3 models in `results/s3` (the third retraining round, `model_results.md` Section 4). Every number below replaces the 2026-12-02 version, which used the first S3 models. The old Section 5 ("S3's Q8 head underperforms") no longer holds; Section 5 now shows the re-measurement.

---

## 0. Summary

| Item | Finding |
|---|---|
| What S5 is | The paper's Fig. 4c: the 3 trained S3 models, tested with Q6 and Q7 skipped and Q5's answer passed to Q8. No retraining |
| S5 result | Test Q9 L2 avg **1.658 ± 0.085 m**, against 1.659 ± 0.084 m for S3; Q8 L1 0.0878 vs 0.0874 |
| S3 vs S5 | **No measurable difference**: 0.000 m, 95% CI [−0.003, 0.005], p = 0.92 (scenario bootstrap) |
| Agreement with the paper | **No.** In the paper, Fig. 4c is clearly worse (Q9 L2 2.62 → 3.24 m, collision rate 1.83% → 2.17%) |
| Main reasons | ① In the data, Q7's answer is **identical to Q5's in 100% of samples**, so Q5's answer gives Q8 the same information; ② the trained Q7 head mostly copies Q5's answer anyway (`model_results.md` L2) |
| What S5 now removes | In the final model, the other CAV's shared plan reaches the model **only through the Q6 head**. S5 skips Q6, so it removes that information completely, and Q9 still does not change |
| Effect on H3 | In our setup S5 **does not support** H3 ("planning-aware prediction matters more than occlusion-aware perception"). Whether H3 can hold now depends on S4 |
| Q8 (re-measured) | The final S3's Q8 is good (93.5% speed accuracy). Giving Q9 the true Q8 class would only improve it by 0.02 m, so the old "Q8 underperforms" finding is resolved |
| Still missing | Collision rate and the official Q1–Q8 metrics on the final models (the official pipeline exists, but the numbers in `evaluation.md` Section 7 come from the first S3 models); occluded / non-occluded results |

---

## 1. How S5 works

**Consistent with the paper and the team plan:** the paper (Sec. V-C-2) uses the same V2V-GoT model and only switches to the simplified prediction graph (Fig. 4c) at test time. The plan says the same: "no retraining; test each of the 3 S3 seeds directly".

| | S3 (Fig. 4a, full graph) | S5 (Fig. 4c, simplified prediction graph) |
|---|---|---|
| Q1–Q5 | unchanged | unchanged (same answers as S3) |
| Q6, Q7 | computed | **skipped** |
| Q8's object input | Q7's answer | **Q5's answer** |
| Q9 | ← Q8 | ← Q8 |
| Other CAV's shared plan | Q6 head only | **not used** (Q6 is skipped) |
| Weights | `results/s3/seed{0,1,2}/best.pt` | **the same weights** |

- Q5 and Q7 answers have exactly the same format (for each object selected by Q4: motion one-hot + 3 s position). So Q5's answer fits directly into the slot where Q8 used to receive Q7's answer, and the Q8 head is unchanged.
- The leak rules still hold, covered by unit tests: Q9 depends on `own_plan` only through the Q8 class, and test-time outputs never read labels.
- Q1–Q4 are computed before the graphs differ, so S5's Q1–Q4 F1 equals S3's (Q1 74.7, Q2 60.6, Q3 19.0, Q4 81.4; `model_results.md` Section 1.2).

**Implementation check (2026-12-09 re-run on the Mac GPU, MPS):**
- With the graph set back to full (`--graph full`), all 3 seeds reproduce the committed S3 metrics (Q9 L2 avg per seed 1.723 / 1.564 / 1.688).
- The re-run S5 reproduces the committed `results/s5` metrics and every statistic in [`results/s3_vs_s5.txt`](../results/s3_vs_s5.txt).
- Re-run and committed predictions select the same objects for every sample, and their numbers differ by less than 10⁻⁴ (Q9 by less than 0.03 mm), which is floating-point noise.

---

## 2. Main results (test split, 3 seeds: 0, 1, 2)

| | Q9 L2 1 s | 2 s | 3 s | **avg** | Q8 speed acc | Q8 steer acc | Q8 L1 |
|---|---|---|---|---|---|---|---|
| S3 | 1.025 ± 0.060 | 1.655 ± 0.087 | 2.296 ± 0.105 | **1.659 ± 0.084** | 93.5 ± 0.5% | 98.2 ± 0.3% | 0.0874 |
| S5 | 1.025 ± 0.061 | 1.655 ± 0.088 | 2.296 ± 0.107 | **1.658 ± 0.085** | 93.4 ± 0.6% | 98.2 ± 0.3% | 0.0878 |

- Q9 L2 avg per seed: S3 = 1.723 / 1.564 / 1.688, S5 = 1.722 / 1.562 / 1.690.
- **Q8 L1** follows the paper's definition: per sample, |speed index error| + |steering index error|, averaged over samples (per seed: S3 0.087 / 0.083 / 0.092, S5 0.089 / 0.082 / 0.093). The paper's example (output fast, slightly left; truth very slow, right; L1 = |0−3| + |1−4| = 6) is a unit test.
- With the `point` L2 definition that `train.py` logs (single waypoint at 1 / 2 / 3 s), the averages are S3 2.625 ± 0.117 and S5 2.625 ± 0.119 (top of `results/s3_vs_s5.txt`).

**Against the paper's Table II:**

| | Q8 L1 | Q9 L2 (m) | Collision rate |
|---|---|---|---|
| Paper: full → simplified prediction | 0.0876 → 0.0900 (+3%) | 2.62 → 3.24 (+24%) | 1.83% → 2.17% |
| Ours: S3 → S5 | 0.0874 → 0.0878 (+0.5%) | 1.659 → 1.658 (no change) | pending, final models |

Our Q8 L1 is now at the paper's level (0.0874 vs 0.0876). Both graphs' Q8 barely changes, but only the paper's Q9 gets worse.

## 3. Statistical tests (S3 − S5, Q9 L2 avg)

Same method as `model_results.md` (`smallgot.training.compare --l2 official`). Full output: [`results/s3_vs_s5.txt`](../results/s3_vs_s5.txt).

| Test | Result | Note |
|---|---|---|
| **Primary:** paired per sample, bootstrap over the 9 test scenarios (10,000 reps) | 0.000 m, 95% CI [−0.003, 0.005], p = 0.92 | The CI contains 0: no difference |
| Robustness: without the scenario with the largest difference (scenario 1) | −0.001 m (−0.1%), 95% CI [−0.004, −0.000], p = 0.001 | S5 is 1 mm worse: statistically detectable, no practical meaning |
| Sign test over scenarios | S5 better in 1 of 9, p = 0.04 | 5 of the 9 scenarios differ by less than 0.5 mm, so the sign is mostly noise |
| Per-sample Wilcoxon signed-rank | p = 0.32 (only 21 samples differ at all) | Assumes independent samples; reference only |
| Seed-level exact permutation (3 vs 3) | p = 1.00 | Smallest possible p is 0.10 |

The seed-averaged Q9 error of S5 differs from S3's on only 21 of the 3,446 test samples (the Wilcoxon n). On every other sample, Q8 picks the same class in both graphs for all 3 seeds, so Q9 is identical.

**Per test scenario (mean over 3 seeds):** no scenario differs by more than 0.033 m.

| Scenario | Samples | S3 | S5 | Difference |
|---|---|---|---|---|
| 0 | 234 | 1.279 | 1.290 | −0.011 |
| 1 | 168 | 5.406 | 5.373 | +0.033 |
| 2 | 228 | 4.188 | 4.192 | −0.004 |
| 3 | 336 | 2.286 | 2.289 | −0.002 |
| 4 | 300 | 0.704 | 0.704 | +0.000 |
| 5 | 560 | 1.693 | 1.693 | +0.000 |
| 6 | 548 | 1.190 | 1.190 | −0.000 |
| 7 | 382 | 1.167 | 1.167 | −0.000 |
| 8 | 690 | 0.765 | 0.765 | +0.000 |

The plan says "no conclusion when the gap between two groups is smaller than the standard deviation". The S3–S5 gap (under 0.001 m) is far smaller than the seed-to-seed standard deviation (about 0.08 m). So the conclusion is **no measurable difference**.

---

## 4. Why S5 equals S3 (measured)

### 4.1 In the data, Q7's answer is Q5's answer

A direct comparison of the Q5 (`qa_type_id` 15) and Q7 (17) answer text in the raw json:

| Split | Q7 answer = Q5 answer (exact text) | Other CAV notable in Q6 |
|---|---|---|
| Train | 12,290 / 12,290 (100%) | 33.8% |
| Test | 3,446 / 3,446 (100%) | 37.5% |

- Q7 is meant to be "Q5's prediction merged with Q6 (the other CAV's plan)". In this data Q7's answer never changes, even when the other CAV is notable. `model_results.md` L2 explains why: when the other CAV is notable it is almost always already in the Q4 / Q5 object list, and Q5's label for it is its true future position, which equals the end of its shared plan (test median difference 0.00 m).
- **Direct effect on S5:** during training, Q8 receives the true answers, and true Q7 = true Q5. So in training, "Q7's answer" and "Q5's answer" were the same input. Swapping Q7 for Q5 leaves only the difference between two heads' prediction errors at test time.

### 4.2 The trained Q7 head mostly copies Q5

Measured on the final S3 models (`model_results.md` L2): Q7's answers are close to Q5's (median 0.8 m apart) and far from Q6's accurate answer about the other CAV. Replacing Q6's answer with the truth does not change Q7's error. This is what teacher forcing teaches: in training, Q7 receives the true Q5 answer, which is exactly Q7's label. So at test time Q7's and Q5's answers are nearly the same, and Q8 sees almost the same input in both graphs.

### 4.3 Q8 does use the passed answer, but Q5's works as well as Q7's

Re-measured on the final S3 models: Q8's object input was replaced by "no objects" at test time, with nothing else changed.

| Q9 L2 avg (m) | Seed 0 | Seed 1 | Seed 2 | Mean | Q8 speed / steer acc |
|---|---|---|---|---|---|
| S3 (Q8 reads Q7's answer) | 1.723 | 1.564 | 1.688 | 1.659 ± 0.084 | 93.5% / 98.2% |
| S5 (Q8 reads Q5's answer) | 1.722 | 1.562 | 1.690 | 1.658 ± 0.085 | 93.4% / 98.2% |
| Q8 reads no object answer | 1.766 | 1.663 | 1.748 | 1.726 ± 0.055 | 93.2% / 97.9% |

- Unlike the first S3 models, where cutting the Q7 → Q8 link changed nothing, Q8 now uses the passed answer: removing it costs 0.07 m (4%).
- That information is the same in Q5's answer and Q7's answer, so S5 loses nothing. **The Q4 → Q5 → Q8 path matters a little; the Q6 / Q7 detour adds nothing.**

### 4.4 S5 removes the other CAV's plan, and Q9 does not change

In the final model, the other CAV's shared plan (`other_cav_plan`) is given **only to the Q6 head**, as in the paper (`model_results.md` D6). In the first S3 models it was an input to the shared encoder, so S5 could not remove it. Now it can: S5 skips Q6, so the other CAV's plan is not used anywhere. S5 = S3 therefore also means that, in our model and this data, **the other CAV's shared plan does not help planning**.

### 4.5 Why the paper sees a difference (speculation, not verified)

In the paper, Fig. 4c's Q8 L1 gets only 3% worse (0.0876 → 0.0900), almost unchanged like ours, yet Q9 L2 gets 24% worse. In Fig. 4, Q9 only receives Q8's answer, so a small Q8 change causing a large Q9 change is hard to explain, and the paper doesn't explain it. Possible explanations:

- the LLM's Q7 **outputs** are better than its Q5 outputs (Table II: Q7 L2 7.61 m, Q5 L2 8.05 m), because the Q7 question contains Q5's answer as context;
- the LLM's Q9 may be sensitive to the exact context text;
- the paper reports a single run with no seeds or significance test, so part of the gap may be run-to-run variation.

These are guesses and shouldn't be written as findings in the report.

---

## 5. Q8 re-measured: the old weakness is resolved

The 2026-12-02 version reported that S3's Q8 head underperformed (82% speed accuracy against 99% for a simple rule on `own_plan`), costing Q9 about 0.5 m. The retraining gave Q8 its own embedding of `own_plan` (`q8_own_plan_embed`) and trained S3 for at least 25 epochs (`model_results.md` Section 4). Re-measured on the final models:

| | Q8 speed accuracy (test) |
|---|---|
| A 4-threshold rule on the mean step length of `own_plan` (< 0.11 / 2 / 4 / 8 m per 0.5 s → stop … fast) | 99.3% |
| Final S3's Q8 head | **93.5%** (first S3 models: 82.1%) |

| Q9 L2 avg (m) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| With the model's own Q8 (reported S3) | 1.723 | 1.564 | 1.688 | 1.659 ± 0.084 |
| With the true Q8 class | 1.637 | 1.654 | 1.630 | 1.640 ± 0.013 |

- A perfect Q8 would now improve Q9 by only **0.02 m** (first S3 models: 0.5 m). The rule shows Q8 could still be 6 points better, but it barely matters for Q9.
- With the true Q8 class, the seed-to-seed spread shrinks from 0.084 to 0.013 m, so most of the remaining spread between seeds still comes from Q8. Seed 1 even gets worse with the true class (1.564 → 1.654); we have not checked why.
- Caveat, unchanged: a near-perfect Q8 is possible only because `own_plan` equals the true future trajectory (`model_results.md` L1). The paper does the same.

---

## 6. What's still missing

| Metric / result | Status | Needs |
|---|---|---|
| Q9 L2 (full test set) | ✅ Sections 2–3 | — |
| Q8 L1 | ✅ Section 2, paper's definition | The official script's `action_edit_dist` on the final models, as a check |
| Collision rate, official Q1–Q8 | ⏳ The official pipeline exists (`smallgot.eval`), but the S3 / S5 numbers in `evaluation.md` Section 7 come from the first S3 models (S3 Q9 L2 1.73, Q8 speed 82%) | Re-run `smallgot.eval` merge + official on the final `results/s3` and `results/s5` |
| Occluded / non-occluded results | ⏳ None | Occlusion grouping (join on `(scenario, t, asker)` in `test_predictions.jsonl`) |

---

## 7. Code (branch `feature/s5`)

| File | Change |
|---|---|
| [`smallgot/models/config.py`](../smallgot/models/config.py) | `S3Config.graph`: `"full"` (default, S3) or `"simplified_prediction"` (S5). `"simplified_perception"` (S4) is not implemented yet |
| [`smallgot/models/small_got.py`](../smallgot/models/small_got.py) | With `graph="simplified_prediction"`, Q6 and Q7 are skipped, Q8 reads Q5's answer, and Q6/Q7 have no loss. Every graph builds the same modules, so S3's `best.pt` loads directly |
| [`smallgot/models/answers.py`](../smallgot/models/answers.py) | Nodes the graph skips (Q6, Q7 in S5) are not exported |
| [`smallgot/training/train.py`](../smallgot/training/train.py) | `evaluate()` reports Q8 L1. `train()` refuses the S5 graph (S5 is never trained) |
| [`smallgot/training/compare.py`](../smallgot/training/compare.py) | `--pair A B` compares any two experiments (by name or path); `--l2 official` uses the paper's L2 |
| [`smallgot/training/s5.py`](../smallgot/training/s5.py) | Loads the S3 models, switches to the simplified prediction graph, tests each seed and saves the results |
| `tests/` | S5 tests (`test_s5.py`, `test_small_got.py` and others): S5 skips Q6/Q7, Q1–Q5 match S3, Q8 reads Q5 and not Q6/Q7, the leak rules, the answer structure, the paper's Q8 L1 example, checkpoint loading. All 123 tests pass on the merged code |

**Reproduce** (from the repo root):

```bash
python -m pytest -q --ignore-glob="* 2.py"                                         # unit tests
python -m smallgot.training.s5 --s3-runs results/s3 --out runs/s5                  # S5 on the 3 seeds in results/s3, under a minute
python -m smallgot.training.s5 --graph full --out runs/s3_check                    # check: the full graph reproduces S3
python -m smallgot.training.compare --pair results/s3 results/s5 --l2 official     # Sections 2-3
```

- `--device` defaults to `auto` (cuda → mps → cpu).
- `s5.py` writes to `runs/s5/`. The committed results in [`results/s5/`](../results/s5/) were exported together with `results/s3/`. Comparing a fresh `runs/s5` with the committed `results/s3` gives the same bootstrap and seed-level results. The tests that count exact per-sample ties (sign test, Wilcoxon, "S5 better on x% of samples") change, though, because floating-point noise of about 10⁻⁵ m breaks the ties. Compare runs exported together (for example `runs/s3_check` vs `runs/s5`) to reproduce those lines exactly.
- The Section 4.3 and Section 5 diagnostics are test-time changes to the loaded models (Q8's object input set to zero; the true Q8 class passed to Q9). They are not part of the committed code.

**Output per seed** (`results/s5/seed<k>/`; the same files as a training run, so `compare` reads them directly):

| File | Contents |
|---|---|
| `config.json` | Model config (`graph = simplified_prediction`), source checkpoint, parameter count (862,509, same as S3), device |
| `test_metrics.json` | Test Q9 L2 (point definition, 1 / 2 / 3 s, avg), Q8 accuracy and L1, per-node losses (no Q6, Q7) |
| `test_predictions.jsonl` | One line per test sample, format as in `model_results.md` Appendix C, but without `q6` and `q7` |

---

## 8. Suggested content for the report

1. **Result:** S5 shows no measurable difference from S3 (Q9 L2 1.658 vs 1.659 m, p = 0.92), unlike the clear degradation of the paper's Fig. 4c (2.62 → 3.24 m).
2. **Explanation (all measured):** in the data, Q7's answers are identical to Q5's, so the planning-aware prediction step has nothing to learn from the labels; the trained Q7 head mostly copies Q5; Q8 does use the passed object answer (0.07 m), but Q5's answer carries the same information.
3. **On the other CAV's plan:** in the final model it reaches only the Q6 head, so S5 removes it completely, and planning does not get worse. In this dataset, the shared plan of the other CAV does not help our model plan.
4. **On H3:** in our setup S5 does not support H3. The cause is the dataset's Q7 labels, so the result says little about planning-aware prediction in general. S5 also changes the graph only at test time, and the encoder was still trained with Q6/Q7 supervision.
5. **Q8:** after retraining, our Q8 L1 (0.0874) matches the paper's (0.0876), and a perfect Q8 would improve Q9 by only 0.02 m. Q8 errors are no longer a confound for S5.
