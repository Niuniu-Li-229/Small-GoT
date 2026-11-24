"""Reproduce the choice of validation scenarios (smallgot/data/dataset.py: VAL_SCENARIOS).

Rule: validation is split from the official TRAIN split by scenario (never by frame, consecutive
frames are near-duplicates). Draw 2000 random 4-scenario sets with seed 0, keep those holding
10-15% of train samples, and pick the set whose Q8 speed+steering distribution is closest (L1) to
the whole train split. This keeps validation representative and leaves rare classes in training.
(The plain seed-0 draw [8, 15, 19, 24] was rejected: it moved half of all 'stop' samples out of
training, while 'stop' is 37% of the test split.)

Usage (from repo root):  python3 -I tools/pick_val_scenarios.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / "Data/DMSTrack/V2V4Real/official_models/train_no_fusion_keep_all/npy/co_llm/v2v4real_3d_grounding_qa_dataset_v2vgot.json"


def main():
    hist = defaultdict(lambda: np.zeros(10))
    for e in json.load(open(QA)):
        if e["qa_type_id"] == 18:
            hist[e["scenario_index"]][e["suggested_speed_idx"]] += 1
            hist[e["scenario_index"]][5 + e["suggested_steering_idx"]] += 1
    ids = sorted(hist)
    total = sum(hist.values())
    n_all = total[:5].sum()
    rng = np.random.default_rng(0)
    best = None
    for _ in range(2000):
        s = sorted(int(x) for x in rng.choice(ids, 4, replace=False))
        h = sum(hist[i] for i in s)
        n = h[:5].sum()
        if 0.10 <= n / n_all <= 0.15:
            err = np.abs(h / n - total / n_all).sum()
            if best is None or err < best[0]:
                best = (err, s, h, n)
    err, s, h, n = best
    pct = lambda v: " ".join(f"{100 * x:.0f}%" for x in v)
    print(f"VAL_SCENARIOS = {s}   ({int(n)} samples, {100 * n / n_all:.1f}% of train)")
    print(f"speed fast/moderate/slow/very slow/stop  val: {pct(h[:5] / n)}   all train: {pct(total[:5] / n_all)}")


if __name__ == "__main__":
    main()
