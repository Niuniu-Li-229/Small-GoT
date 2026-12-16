"""Q9 L2 on occluded vs non-occluded test samples.

    python -m smallgot.eval.groups                      # S0, S1, S3, S4, S5 from results/
    python -m smallgot.eval.groups --out runs/groups/q9_l2_by_group.json

A sample is *occluded* when its Q3 label is not empty: at least one notable object is invisible
to the asking CAV (only the other CAV sees it). Predictions are matched to labels on
(scenario, t, asker). L2 is the official definition (mean of the 1 s / 2 s / 3 s averages over
the first 2 / 4 / 6 waypoints). Learned models are reported as mean ± std over seeds.

Collision rate per group is not computed: with S3's overall rate of 0.14%, the 554 occluded
samples contain less than one collision, too few to compare (see the final report, Section 3.6).

Used for the occlusion results of the final report.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from smallgot.data import SmallGoTData

MODELS = {"S0": ["s0"], "S1": ["s1/seed0", "s1/seed1", "s1/seed2"], "S3": ["s3/seed0", "s3/seed1", "s3/seed2"],
          "S4": ["s4/seed0", "s4/seed1", "s4/seed2"], "S5": ["s5/seed0", "s5/seed1", "s5/seed2"]}


def official_l2(pred, gt):
    d = np.linalg.norm(np.asarray(pred) - np.asarray(gt), axis=-1)
    return float(np.mean([d[:2].mean(), d[:4].mean(), d.mean()]))


def labels(split="test"):
    """{(scenario, t, asker): (occluded, Q9 ground truth)}."""
    data = SmallGoTData(split)
    out = {}
    for i in range(len(data)):
        s = data[i]
        m = s["meta"]
        out[(m["scenario"], m["t"], m["asker"])] = (bool(s["labels"]["q3"]["valid"].any()), s["labels"]["q9"]["traj"])
    return out


def group_l2(pred_file, truth):
    errors = {True: [], False: []}
    for line in open(pred_file):
        r = json.loads(line)
        occluded, gt = truth[(r["scenario"], r["t"], r["asker"])]
        errors[occluded].append(official_l2(r["answers"]["q9"]["traj"], gt))
    return {"occluded": float(np.mean(errors[True])), "non_occluded": float(np.mean(errors[False]))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="runs/groups/q9_l2_by_group.json")
    args = p.parse_args(argv)

    truth = labels()
    n_occ = sum(o for o, _ in truth.values())
    print(f"test samples {len(truth)}: occluded {n_occ} ({n_occ / len(truth):.1%}), non-occluded {len(truth) - n_occ}")
    summary = {"n_occluded": n_occ, "n_non_occluded": len(truth) - n_occ, "models": {}}
    print(f"{'model':6s} {'occluded':>14s} {'non-occluded':>14s}")
    for model, runs in MODELS.items():
        rows = [group_l2(Path(args.results) / run / "test_predictions.jsonl", truth) for run in runs]
        entry = {}
        for g in ("occluded", "non_occluded"):
            v = [r[g] for r in rows]
            entry[g] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": v}
        summary["models"][model] = entry
        fmt = lambda e: f"{e['mean']:.2f}" + (f" ± {e['std']:.2f}" if len(runs) > 1 else "")  # noqa: E731
        print(f"{model:6s} {fmt(entry['occluded']):>14s} {fmt(entry['non_occluded']):>14s}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
