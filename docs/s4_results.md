# S4 (simplified perception graph): results and notes

> Owner: Yuxi | Last updated: 2026-12-09 | Branch: `feature/s4`
>
> This document covers how S4 is implemented, its test results, the statistical comparison with S3, and an explanation of the result.
> Data formats follow [`data_interface.md`](data_interface.md), the model and the S3 results follow [`model_results.md`](model_results.md), the evaluation pipeline follows [`evaluation.md`](evaluation.md), and S5 is in [`s5_results.md`](s5_results.md). They are not repeated here.
>
> **Every Q9 L2 here uses the official definition** (1 s / 2 s / 3 s is the mean error over the first 2 / 4 / 6 waypoints, and "avg" is the mean of the three), in metres, over the 3,446 test samples. Q4 F1 uses the official scoring (`smallgot.training.grounding`, 4 m threshold). S3 and S4 are mean ± std over seeds 0, 1, 2.

---

## 0. Summary

| Item | Finding |
|---|---|
| What S4 is | The paper's Fig. 4b, trained the paper's way: S3's model trained on all nine nodes **plus one extra "Q4 without context" sample per training sample**, then tested with Q1–Q3 skipped and Q4 answering without context |
| S4 result | Test Q9 L2 avg **1.665 ± 0.097 m**, against 1.659 ± 0.084 m for S3; Q4 F1 **78.2 ± 5.9** against 81.4 ± 3.9 |
| S3 vs S4 | **No measurable difference** in Q9: −0.007 m, 95% CI [−0.213, 0.122], p = 0.94 (scenario bootstrap). The Q4 F1 gap (−3.2 points) is smaller than the seed-to-seed spread |
| Same weights, with vs without context | On the **same S4 models**, removing the Q1–Q3 context changes Q4 F1 from 77.2 to 78.2 (no loss) and Q9 L2 from 1.654 to 1.665 m (+0.011 m, p = 0.06). In our model, the occlusion-aware context does not help Q4 |
| Agreement with the paper | **Partly.** The paper also finds only a small effect (Q4 F1 60.8 → 58.0, collision rate 1.83% → 1.89%), but its Q9 gets clearly worse (2.62 → 2.84 m). Ours does not |
| Effect on H3 | S4 ≈ S3 and S5 ≈ S3, so "simplified prediction is worse than simplified perception" **is not supported**: neither simplification measurably changes planning |
| Side finding | S4's Q8 is weaker than S3's (speed accuracy 90.2 ± 3.3% vs 93.5%), with the same weights on either graph, so it comes from the training run, not the graph |
| Still missing | Collision rate and the official Q5–Q8 metrics (official pipeline); occluded / non-occluded results |

---

## 1. Definition and the change from the team plan

**The paper (Sec. V-C-1):** "we first create additional training data samples of Q4. Overall Notable Objects but without context. Then we train another model with newly generated data samples and the existing training dataset, and perform testing inference following the simplified perception graph Figure 4b."

**The team plan** defined S4 differently: remove the Q1–Q3 heads (and their losses) and retrain. We follow the paper, as [`model_results.md`](model_results.md) D7 asks. Both versions retrain a model with 3 seeds and compare Q4 F1 and Q5–Q9 with S3. They differ in what is removed:

| | Team plan | Paper / this implementation |
|---|---|---|
| Q1–Q3 in training | Removed (no heads, no supervision) | **Kept** (the whole existing training set) |
| Extra training data | None | One "Q4 without context" sample per training sample |
| What the comparison measures | No Q1–Q3 context **and** no Q1–Q3 supervision of the shared encoder, mixed | Only whether Q4 benefits from the Q1–Q3 context at test time |

The report should mention this deviation from the plan.

## 2. How S4 works

In the paper, a question "without context" is the same Q4 question with the Q1 / Q3 answers left out. Our Q4 head reads those answers as inputs (a flag per detection and the mean of the flagged detection tokens, for Q1 and for Q3). So:

| | S3 (Fig. 4a) | S4 training | S4 testing (Fig. 4b) |
|---|---|---|---|
| Q1, Q2, Q3 | computed | computed, with their losses (as in S3) | **skipped**, not exported |
| Q4 input | own plan + Q1 + Q3 answers | as in S3, **plus** a second pass of the same Q4 head with empty Q1 / Q3 context | own plan + **empty** Q1 / Q3 context |
| Q4 loss | Q4 label | Q4 label for both passes (`q4_no_context`, same weight as Q4) | — |
| Q5–Q9 | as in Fig. 4a | as in S3 (teacher forcing) | as in S3, using the no-context Q4 answer |

- **The own plan stays in Q4's input**: the paper's Q4 question contains the asker's planned trajectory, with or without context.
- **Training settings are exactly S3's**: lr 3e-4, dropout 0.1, at least 25 epochs before selection, the same selection rule (validation Q9 L2 averaged over 3 epochs) and the same parameter count (862,509). Validation, model selection and testing run on the S4 graph.
- S4 and S3 checkpoints have the same modules, so an S4 model can also be tested on the full graph (Section 4). That gives a second, within-model comparison.
- The leak rules hold on the S4 graph and are unit-tested: test-time outputs never read labels, and Q9 depends on the own plan only through the Q8 class.

**Training cost (Mac GPU, MPS):** 37 / 40 / 38 epochs, 1,536 / 1,725 / 1,598 s for seeds 0 / 1 / 2. Selected epochs: 26 / 29 / 27 (S3: 37 / 47 / 26).

---

## 3. Main results (test split, 3 seeds)

| | Q4 F1 | Q9 L2 1 s | 2 s | 3 s | **avg** | Q8 speed acc | Q8 steer acc | Q8 L1 |
|---|---|---|---|---|---|---|---|---|
| S3 | 81.4 ± 3.9 | 1.025 ± 0.060 | 1.655 ± 0.087 | 2.296 ± 0.105 | **1.659 ± 0.084** | 93.5 ± 0.5% | 98.2 ± 0.3% | 0.087 ± 0.005 |
| S4 | 78.2 ± 5.9 | 1.028 ± 0.063 | 1.660 ± 0.100 | 2.308 ± 0.128 | **1.665 ± 0.097** | 90.2 ± 3.3% | 98.2 ± 0.2% | 0.121 ± 0.030 |

- Per seed, Q9 L2 avg: S3 = 1.723 / 1.564 / 1.688, S4 = 1.738 / 1.702 / 1.556.
- Per seed, Q4 F1: S3 = 84.0 / 83.4 / 76.9, S4 = 71.7 / 79.9 / 83.0. S4 is lower on two seeds and higher on one.
- Q4 precision / recall (4 m): S3 84.1 / 79.0, S4 86.3 / 71.5. Without context, Q4 selects fewer objects: it is more precise but misses more.

**Against the paper's Table II:**

| | Q4 F1 | Q8 L1 | Q9 L2 (m) | Collision rate |
|---|---|---|---|---|
| Paper: V2V-GoT → simplified perception | 60.8 → 58.0 (−2.8) | 0.0876 → 0.0958 | 2.62 → 2.84 (+8%) | 1.83% → 1.89% |
| Ours: S3 → S4 | 81.4 → 78.2 (−3.2) | 0.087 → 0.121 | 1.659 → 1.665 (+0.4%) | pending |

The Q4 drop is about the same size as the paper's. The paper reports one run; with 3 seeds, ours is within the seed spread (Section 5). The paper's Q9 change (+8%) does not appear in ours.

## 4. Same weights, with and without the Q1–Q3 context

S3 and S4 are different training runs, so their gap mixes the graph with training noise. Testing the **same S4 models** on both graphs isolates the context: `s5 --s3-runs results/s4 --graph full`.

| S4 models on … | Q1 F1 | Q2 F1 | Q3 F1 | Q4 F1 | Q9 L2 avg | Q8 speed acc |
|---|---|---|---|---|---|---|
| the full graph (Q4 gets the Q1 / Q3 answers) | 66.2 ± 1.8 | 56.8 ± 3.3 | 16.6 ± 2.7 | 77.2 ± 6.4 | 1.654 ± 0.098 | 90.4% |
| the S4 graph (no context) | — | — | — | **78.2 ± 5.9** | 1.665 ± 0.097 | 90.2% |

- **Q4 is not helped by the context.** Per seed, Q4 F1 with / without context: 70.4 / 71.7, 78.2 / 79.9, 83.1 / 83.0.
- **Q9 is 0.011 m better with the context** (scenario bootstrap: 95% CI [−0.029, 0.000], p = 0.06; S4's Q9 is better on only 1.1% of samples). That is detectable but tiny.
- The full-graph S4 models are close to S3 on Q9 (1.654 vs 1.659), so the extra no-context training did not hurt the rest of the model.

## 5. Statistical tests (S3 − S4, Q9 L2 avg)

Same method as `model_results.md` (`smallgot.training.compare --l2 official`). Full output: [`results/s3_vs_s4.txt`](../results/s3_vs_s4.txt).

| Test | Result | Note |
|---|---|---|
| **Primary:** paired per sample, bootstrap over the 9 test scenarios (10,000 reps) | −0.007 m, 95% CI [−0.213, 0.122], p = 0.94 | The CI contains 0: no difference |
| Robustness: without the scenario with the largest difference (scenario 8) | −0.075 m (−4.0%), 95% CI [−0.291, 0.031], p = 0.33 | Same conclusion |
| Sign test over scenarios | S4 better in 5 of 9, p = 1.00 | — |
| Per-sample Wilcoxon signed-rank | p = 5 × 10⁻⁶ | Assumes independent samples, so the p-value is far too small; reference only |
| Seed-level exact permutation (3 vs 3) | p = 0.80 | Smallest possible p is 0.10 |

**Per test scenario (mean over 3 seeds):** unlike S5, the per-scenario differences are large in both directions, because S3 and S4 are separately trained models.

| Scenario | Samples | S3 | S4 | Difference |
|---|---|---|---|---|
| 0 | 234 | 1.279 | 1.484 | −0.205 |
| 1 | 168 | 5.406 | 6.600 | −1.194 |
| 2 | 228 | 4.188 | 4.160 | +0.028 |
| 3 | 336 | 2.286 | 2.185 | +0.101 |
| 4 | 300 | 0.704 | 0.763 | −0.059 |
| 5 | 560 | 1.693 | 1.716 | −0.022 |
| 6 | 548 | 1.190 | 1.142 | +0.049 |
| 7 | 382 | 1.167 | 1.151 | +0.015 |
| 8 | 690 | 0.765 | 0.500 | +0.265 |

The S3–S4 gap (0.007 m) is far smaller than the seed-to-seed standard deviation (about 0.09 m), so by the plan's rule the conclusion is **no measurable difference**.

---

## 6. Why S4 is close to S3

These are explanations supported by the measurements, not proofs.

1. **Our inputs already carry the visibility information.** Every detection is tagged with the CAV that detected it (`data_interface.md`). Whether an object is visible to the asker or seen only by the other CAV, which is what Q1–Q3 are about, is close to known from the input. The team plan already warned that S4 needs careful interpretation for this reason.
2. **The Q4 label is a rule on the plan and the objects.** Q4 is "the at most 3 nearest objects within 10 m of the planned trajectory" (`model_results.md` L3). The Q4 head reads the detections and the own plan directly, so it can learn this rule without Q1 / Q3.
3. **The Q3 context is weak.** Q3 F1 is low (S3 19.0, S4 models 16.6), so the "invisible notable objects" answer passed to Q4 is mostly wrong or empty.
4. **Q9 barely depends on Q4.** Cutting Q8's object input entirely costs only 0.07 m (`s5_results.md` Section 4.3), so a few points of Q4 F1 cannot move Q9 much.

**Why the paper's Q9 drops by 8% (speculation):** the LLM reads its detections only as features, without a per-object source tag, so the Q1–Q3 answers may carry more new information for it. As with S5, the paper reports a single run, so part of the gap may be run-to-run variation.

## 7. Side finding: S4's Q8 is weaker

S4's Q8 speed accuracy is 91.9 / 86.4 / 92.3% per seed (S3: 93.1 / 94.1 / 93.2%), and its Q8 L1 is 0.121 against 0.087. On the full graph the same models give the same Q8 (92.0 / 87.0 / 92.1%), so the weakness comes from these training runs, not from removing the context.

The S4 runs also stopped earlier (selected epochs 26 / 29 / 27 against S3's 37 / 47 / 26), and their Q1 F1 on the full graph (66.2) is below S3's (74.7). A plausible cause is that the perception heads and Q8 had less training. This doesn't change the Q9 conclusion, but it is one reason S4's Q4 F1 is below S3's.

---

## 8. What's still missing

| Metric / result | Status | Needs |
|---|---|---|
| Q9 L2, Q4 F1, Q8 L1 | ✅ Sections 3–5 | — |
| Collision rate, official Q5–Q8 | ⏳ None | `smallgot.eval` merge + official on `results/s4` (the pipeline skips the missing Q1–Q3) |
| Training / inference cost | ⏳ Training time in Section 2 only | Add S4 to `smallgot.eval.cost` |
| Occluded / non-occluded results | ⏳ None | Occlusion grouping (join on `(scenario, t, asker)` in `test_predictions.jsonl`). The plan says to focus on this subset for S4 |

---

## 9. Code (branch `feature/s4`)

| File | Change |
|---|---|
| [`smallgot/models/config.py`](../smallgot/models/config.py) | New graph `"simplified_perception"` and the extra loss name `Q4_NO_CONTEXT` (weighted like Q4) |
| [`smallgot/models/small_got.py`](../smallgot/models/small_got.py) | With `graph="simplified_perception"`: in training, the full graph plus the no-context Q4 pass and its loss; in eval, Fig. 4b (Q1–Q3 skipped, Q4 with empty context). Losses are computed only for the nodes the graph ran. The other graphs' computation is unchanged |
| [`smallgot/models/answers.py`](../smallgot/models/answers.py) | Nodes the graph skips (Q1–Q3 in S4) are not exported |
| [`smallgot/training/train.py`](../smallgot/training/train.py) | `--model s4`: S3's config on the S4 graph, with S3's `min_epochs` |
| [`smallgot/training/s5.py`](../smallgot/training/s5.py) | Also loads S4 runs, so `--graph full` tests the S4 models on the full graph (Section 4) |
| `tests/` | 12 new tests: S4 skips Q1–Q3 and its outputs don't depend on those heads, Q4 has no context but reads the own plan, S4 training = S3 + the no-context Q4 loss, checkpoint interchange, leak rules, answer structure, a training run with fake data. All 135 tests pass |

**Unchanged results:** after the change, S3 (`s5 --graph full`) and S5 on `results/s3` reproduce the earlier runs byte for byte (predictions and metrics, all 3 seeds).

**Reproduce** (from the repo root):

```bash
python -m pytest -q --ignore-glob="* 2.py"                                    # unit tests
python -m smallgot.training.train --model s4 --seed 0 1 2                      # S4, about 27 min per seed (Mac MPS)
python -m smallgot.training.compare --pair results/s3 results/s4 --l2 official # Sections 3 and 5
python -m smallgot.training.grounding --runs results/s4 --nodes q4             # Q4 F1
python -m smallgot.training.s5 --s3-runs results/s4 --graph full --out runs/s4_full   # Section 4
python -m smallgot.training.grounding --runs runs/s4_full                      # Section 4, Q1-Q4 with context
```

**Outputs** ([`results/s4/seed<k>/`](../results/s4/), the same files as an S3 run): `config.json` (`graph = simplified_perception`), `metrics.jsonl`, `best.pt`, `test_metrics.json`, `test_predictions.jsonl` (no `q1`–`q3`). Also [`results/s3_vs_s4.txt`](../results/s3_vs_s4.txt) and [`results/s4_grounding_f1.json`](../results/s4_grounding_f1.json).

---

## 10. Suggested content for the report

1. **Definition:** S4 follows the paper (extra "Q4 without context" training samples, Fig. 4b at test time), not the team plan's "remove Q1–Q3 and retrain". Say why: this isolates the context, which is what the paper measures.
2. **Result:** S4 shows no measurable difference from S3 in planning (Q9 L2 1.665 vs 1.659 m, p = 0.94). Q4 F1 is 3.2 points lower (78.2 vs 81.4), about the paper's drop (2.8), but within our seed spread.
3. **Within-model check:** on the same weights, the Q1–Q3 context doesn't improve Q4 (77.2 with vs 78.2 without) and improves Q9 by only 0.011 m.
4. **Interpretation:** our inputs tag each detection with the CAV that saw it, so the occlusion reasoning of Q1–Q3 adds little. This is a property of our small-model input design, not evidence against occlusion-aware perception in general.
5. **H3:** S4 ≈ S3 and S5 ≈ S3, so H3 is not supported; neither simplified graph changes planning measurably in our setup.
