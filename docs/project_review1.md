# Open findings and possible improvements (for team review)

> Last updated: 2026-12-02 | Branch: `feature/s5` | Status: **for discussion, nothing here is decided**
>
> This document collects the problems found so far while running S5 and preparing S4, each with the evidence and a way to re-check it, followed by **possible** ways to address them. The options are starting points for discussion, not recommendations to implement as written. Please re-evaluate them; there may well be better approaches.
>
> Related documents: [`data_interface.md`](data_interface.md) (data), [`model_results.md`](model_results.md) (S1 / S3), [`s5_results.md`](s5_results.md) (S5), `docs/evaluation.md` on branch `feature/eval` (official evaluation).

---

## 0. Summary

| # | Finding | Type | Affects |
|---|---|---|---|
| F1 | In the dataset, every Q7 answer is word-for-word identical to the Q5 answer | Dataset property (same data as the paper) | S5, Q5/Q7 metrics, H3 |
| F2 | The other CAV's plan is a shared encoder input in our model, but appears only in the Q6/Q7 question text in the paper | Our design choice | S5, interpretation of H3 |
| F3 | The Q8 head is much weaker than its inputs allow (82% vs 99.2% speed accuracy); this costs Q9 about 0.5 m | Training setup | S3 (main result), S4, S5 |
| F4 | Q8 relies on the encoder's scene summary and ignores the answer passed from Q7 | Measured behaviour | S5, the "does the chain matter" story |
| F5 | There is no Q4 F1 code in the repo | Pipeline gap | S4 (its main metric) |
| F6 | Practical issues: data setup instructions, Mac GPU crash on older macOS | Setup | Anyone reproducing |

The S1 vs S3 main result (S3 2.76 m vs S1 4.85 m Q9 L2) is **not** contradicted by any of these. F3 suggests S3 could be even better, and F2 is about how well the ablations can be interpreted.

---

## 1. Findings

### F1. Q7's answer is always identical to Q5's answer (dataset)

**Evidence:** comparing the raw answer text of Q5 (`qa_type_id` 15) and Q7 (17) in `..._v2vgot.json`:

| Split | Q7 text == Q5 text | Other CAV marked notable in Q6 |
|---|---|---|
| Train | 12,290 / 12,290 (100%) | 33.8% |
| Test | 3,446 / 3,446 (100%) | 37.5% |

- The paper (Sec. III-E) intends Q7 to merge Q6 into Q5: *"If the answer of Q6 indicates that another CAV is a notable object, the model is expected to learn to use that CAV's planned future trajectory as its predicted future trajectory."* The released labels never do this.
- The Q7 *question* does contain Q6's answer as context; only the *answer* repeats Q5.
- Possible cause (not verified): the other CAV may never be among the Q4/Q5 objects, so there is nothing to replace.
- This is the same dataset the paper used (110,610 train / 31,014 test QA pairs, as reported in the paper), so the paper's model was trained on the same identical labels.

**Consequences:**
- S5 swaps Q7's answer for Q5's, which are the same targets, so S5 ≈ S3 is expected.
- The official Q5 and Q7 metrics share the same ground truth.
- `data_interface.md` §6.1 describes Q7 as "the same as Q5" in format; it does not say the content is identical.

**Re-check:**
```python
import json
qa = json.load(open("Data/DMSTrack/V2V4Real/official_models/no_fusion_keep_all/npy/co_llm/"
                    "v2v4real_3d_grounding_qa_dataset_v2vgot.json"))
ans = {(e["global_timestamp_index"], e["asker_cav_id"], e["qa_type_id"]): e["conversations"][1]["value"] for e in qa}
keys = {(t, a) for t, a, _ in ans}
print(sum(ans[(t, a, 15)] == ans[(t, a, 17)] for t, a in keys), "/", len(keys))
```

### F2. Where the other CAV's plan enters the model (our design vs the paper)

**Evidence:** the share of question texts that contain the other CAV's plan (`"Its planned future trajectory"`), test split:

| Q1–Q5 | Q6 | Q7 | Q8 | Q9 |
|---|---|---|---|---|
| 0% | 100% | 100% (through Q6's answer as context) | 0% | 0% |

| | Paper | Ours |
|---|---|---|
| Other CAV's plan | Only in the Q6 / Q7 question text. The LLM's visual tokens are detector features only (Sec. IV-A) | `other_cav_plan` is a **shared encoder input** (`data_interface.md` §4.1), so every head sees it, including Q8, Q9 and S1 |
| `own_plan` (for comparison) | Only in some question texts | Kept **out** of the encoder, given only to the heads whose questions contain it |

- This was a deliberate team choice: the plan specifies the same inputs for S1–S5, including the other CAV's shared plan.
- **Consequence:** in the paper, skipping Q6/Q7 (Fig. 4c) removes the other CAV's plan from the model completely. In ours, S5 removes the Q6/Q7 *heads* but the plan still reaches every head through the encoder. So our S5 cannot answer "does planning-aware prediction help".

### F3. The Q8 head underperforms (training setup)

**Evidence 1: a simple rule beats Q8.** Q8's speed label is computed from the true future trajectory with thresholds, and Q8 receives that trajectory as `own_plan`. Mean step length (metres per 0.5 s) from the asker's current position through the 6 waypoints, with 4 thresholds fitted on train:

| Speed class | stop | very slow | slow | moderate | fast |
|---|---|---|---|---|---|
| Mean step (m per 0.5 s) | < 0.11 | 0.11–2 | 2–4 | 4–8 | > 8 |

| | Q8 speed accuracy (test) |
|---|---|
| 4-threshold rule on `own_plan` | **99.2%** (train 99.0%) |
| S3's Q8 head | 79–85% (mean 82.1%) |

**Evidence 2: the cost to Q9.** S3 checkpoints run with the *true* Q8 class given to Q9, everything else unchanged:

| Q9 L2 avg (m) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Model's own Q8 (reported S3) | 2.551 | 3.057 | 2.675 | 2.76 ± 0.26 |
| True Q8 class | 2.204 | 2.316 | 2.275 | 2.27 ± 0.06 |

- Most of S3's seed-to-seed variance comes from Q8: seed 1 has the worst Q8 (79%) and the worst Q9.
- The paper's Q8 L1 (0.0876) vs ours (about 0.24) fits "the paper's Q8 is nearly always right, ours is not".

**Likely causes (not verified):**
1. **Loss scale imbalance.** All `loss_weights` are 1.0, but the losses differ hugely in size (S3 seed 0, test): Q5 8.69, Q7 8.21, Q9 2.22, Q8 0.46, Q1–Q4 0.08–0.40. Training is dominated by the Q5/Q7 regression terms. The config comment says "start equal, tune on validation"; the weights were never tuned.
2. `plan_embed` (one layer) is shared by six heads, and its gradients come mostly from Q5/Q7.
3. Model selection uses validation Q9 L2 only.

**Caveat:** a near-perfect Q8 works precisely because `own_plan` equals the true future (`model_results.md` §3.1). The paper does the same, so improving Q8 is faithful to the paper, but more of S3's lead over S1 would come from this, and the report must say so.

**Re-check (rule):** for each sample, `step = norm(diff(vstack([asker_pos, own_plan]))).mean()`, then `class = 4 - searchsorted([0.11, 2, 4, 7.99], step, side="right")` (index order: fast = 0 ... stop = 4).

### F4. Q8 relies on the encoder, not on the passed answer (measured)

- `model_results.md` §3.2: removing Q7's answer from Q8's input at test time leaves S3 unchanged (Q8 82.1% → 82.8%, Q9 2.76 → 2.71 m).
- Our Q8 input is `[e.scene, own_plan, pooled Q7 answer]`. `e.scene` is the encoder's summary of the whole scene: all detections, both CAVs, and the other CAV's plan.
- This mirrors the paper, where every question also receives the full perception features (visual tokens) plus the context text. The difference is in use: our encoder is trained jointly with the heads, so its summary already holds what Q8 needs, while the paper's visual tokens come from a frozen detector and the context text gives exact positions. The second part is a hypothesis.

### F5. No Q4 F1 code in the repo

- The plan's main S4 metric is Q4 F1, compared between S3 and S4.
- The 66.5% Q4 F1 in `model_results.md` §3.3 was a one-off calculation; no code for it exists in `smallgot/`, `tools/` or `tests/`, and `evaluate()` reports only Q9 L2 and Q8 metrics.
- The paper's matching rule (V2V-LLM supplementary §9): a predicted object counts as correct if its centre is within 4 m of a ground-truth object's centre; answers list at most 3 objects. An internal version should follow the official script's matching exactly, so the official numbers line up with it.

### F6. Practical issues (setup)

- **Data setup:** step 2 of `data_interface.md` §1.1 (`unzip` inside `Data/`) puts the features zip's folders in `Data/<method>/` instead of `Data/DMSTrack/V2V4Real/official_models/<method>/`, so the checks fail with `0000_gt.npy` not found. Moving `no_fusion_keep_all/` and `train_no_fusion_keep_all/` into `official_models/` fixes it. The label zip already unpacks to the right place.
- **Mac GPU:** with torch 2.15 on macOS 14.5, any MPS linear layer crashes (`MPSNDArray arrayViewWithShape:strides: unrecognized selector`). Use `--device cpu` there (training about 1 min per epoch); after upgrading macOS, MPS works and gives results bit-identical to CPU.
- **Python:** if `python3` resolves to a pyenv shim even after `conda activate`, call the env's interpreter directly.

---

## 2. Possible ways forward (for discussion)

Each option lists what it addresses, its cost, and its risks. They are not mutually exclusive, and none is agreed. Timeline reminder from the plan: S4/S5 runs Dec 4–10, results freeze Dec 10, slides Dec 12, report Dec 16.

### O1. Rebalance the training losses so Q8 learns properly (addresses F3)

- **Idea:** scale the node losses to comparable sizes before summing. Possible ways:
  - hand-tuned `loss_weights` (for example down-weighting Q5/Q7), chosen on validation;
  - normalising each loss by a running mean of its own size;
  - learned uncertainty weighting (Kendall et al., 2018).
- **Check first:** does Q8's validation accuracy approach the rule's ~99%, and does Q9 L2 move towards ~2.3 m?
- **Cost:** retrain S3 (about 1 h for 3 seeds on a GPU), re-run S5 (1 min), and train S4 with the same setup.
- **Risks:**
  - changes the main S3 numbers that are already written up;
  - widens the part of S3's advantage that comes from `own_plan` (see the F3 caveat);
  - S1 has only one loss, so it is unaffected, which is fine for fairness but should be stated.
- **Alternatives worth considering:** select the best epoch on a combined validation score, not Q9 only; or give Q8 its own `own_plan` embedding.

### O2. Route the other CAV's plan like the paper does (addresses F2)

- **Idea:** remove `other_cav_plan` from the encoder and give it only to the Q6 head, the same treatment as `own_plan`. Then S5 truly removes the other CAV's plan, as in the paper.
- **Cost:** retrain S1 and S3 (about 2 h together), re-run S5, and redo the S1 vs S3 statistics.
- **Risks:**
  - changes the agreed input set in the plan ("S1–S5 inputs are the same");
  - S1 would no longer see the other CAV's plan at all. Is that the right baseline? Check what V2V-LLM's direct planner received;
  - with F1 (Q7 = Q5 labels), even this may not make Q6/Q7 matter, because nothing in the labels rewards using the plan.
- **Cheaper diagnostic first:** on the existing S3 checkpoints, zero `other_cav_plan` at test time and see whether Q9 changes. This is out of the training distribution, so read it as a rough signal only, but it shows whether the plan matters at all.

### O3. Test whether the chain of answers carries information at all (addresses F4)

- **Idea:** an extra ablation where Q8 (or Q8 and Q9) cannot read `e.scene` and must rely on `own_plan` plus the passed answers. If performance collapses, the chain carries little information on its own; if it holds, the chain is informative but simply unused in S3.
- **Risks:** not paper-faithful (the paper's Q8 also sees the scene), so it is purely diagnostic and needs clear labelling in the report.

### O4. Planning-aware Q7 labels (addresses F1)

- **Idea:** build Q7 labels that actually merge Q6, for example by replacing the prediction for an object that is the other CAV with its shared plan's 3 s point.
- **Risks:**
  - changes the official labels, so our Q7 numbers would no longer be comparable with the paper's;
  - F1 suggests the other CAV may never appear among the Q4 objects, so this may change nothing;
  - probably the most expensive and least faithful option. Listed for completeness.

### O5. Change nothing; report the limitations clearly

- **Idea:** keep all current runs and explain F1–F4 in the report: S5 has no measurable effect, and the reasons are measured (F1, F2, F4); S3's Q8 leaves about 0.5 m on the table (F3).
- **Cost:** none beyond writing.
- **Risks:** H3 stays unsupported by S5, and the S5 discussion is weaker. This is still an honest and defensible outcome.

### Rough comparison

| Option | Addresses | Changes S3 main result? | Paper-faithful? | Approx. cost |
|---|---|---|---|---|
| O1 loss rebalance | F3 | Yes | Yes (paper's Q8 is near-perfect) | ~1 h + S4 / S5 reruns |
| O2 plan routing | F2 | Yes (S1 too) | Closer to the paper's information flow | ~2 h + stats |
| O2 diagnostic only | F2 (evidence) | No | n/a | minutes |
| O3 chain-only ablation | F4 (evidence) | No | No (diagnostic) | ~1 h + small code change |
| O4 new Q7 labels | F1 | Yes | No | Highest |
| O5 report only | — | No | — | Writing only |

---

## 3. Questions for the team

1. **S3 and Q8 (F3 / O1):** do we retrain S3 with rebalanced losses before S4 starts, or freeze S3 as is and report F3 as a limitation? S4 must use the same training setup as whatever S3 we report.
2. **Other CAV's plan (F2 / O2):** keep the agreed input design and explain the S5 limitation, or move the plan out of the encoder (S1 and S3 retrain)? Is there a better way to make S5 test what the paper tested?
3. **Scope:** given the Dec 10 freeze, which of O1–O3, if any, are worth the time? The plan's cut order still applies (S2 first, then rule merges, then DeepSets, then S4/S5 down to 2 seeds; S1 and S3 keep 3 seeds).
4. **Anything missed:** are there better explanations or fixes than the ones above?

---

## 4. Notes for an AI assistant reading this

- Ground truth for the data format is `data_interface.md`; for the model, `smallgot/models/small_got.py` and `model_results.md`; for the plan and proposal, the files in `References/` (read `References/README.md` first).
- Numbers in this document come from the committed checkpoints in `results/s3/seed{0,1,2}/best.pt`, the S5 results in `results/s5/`, and the raw QA json. Re-run the checks in Sections F1 and F3 before relying on them.
- `S3Config.graph` (`"full"` / `"simplified_prediction"`) exists on `feature/s5`. S4 (`"simplified_perception"`) is planned to follow the team plan: remove the Q1–Q3 heads and losses; Q4 reads only the detection tokens plus `own_plan`; retrain 3 seeds.
- Do not move `own_plan` into the shared encoder; leak tests in `tests/test_small_got.py` guard this.
- Treat every option above as a proposal to evaluate, not a decided change. Check any proposal against the plan's roles, experiment definitions and deadlines, and flag conflicts.
