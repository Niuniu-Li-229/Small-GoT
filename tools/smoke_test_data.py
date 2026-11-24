"""Smoke test for smallgot.data: build every sample of a few scenarios and check invariants.

Usage (from repo root):
  python3 -I tools/smoke_test_data.py                     # 3 scenarios of each split (train/val/test)
  python3 -I tools/smoke_test_data.py --split test --all  # every sample of one split
Needs numpy only. Exits with an error if any invariant fails.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smallgot.data import N_MAX, SmallGoTData  # noqa: E402

ENC_SHAPES = {"det_boxes": (2, N_MAX, 7), "det_score": (2, N_MAX), "det_source": (2, N_MAX), "det_mask": (2, N_MAX),
              "asker_id": (), "asker_state": (2, 3), "other_cav_state": (2, 3), "other_cav_plan": (6, 2), "has_prev": ()}


def check_split(split, scenarios):
    data = SmallGoTData(split, scenarios=scenarios)
    s2 = SmallGoTData(split, scenarios=scenarios, own_sensors_only=True)
    n_obj = {q: 0 for q in ("q1", "q2", "q3", "q4", "q5", "q7")}
    n_unm = dict.fromkeys(n_obj, 0)
    dims, no_prev, dropped = [], 0, 0
    t0 = time.time()
    for i in range(len(data)):
        x = data[i]
        enc, lab, meta = x["encoder"], x["labels"], x["meta"]
        where = f"{split} sample {i} (t={meta['t']}, asker={meta['asker']})"

        assert set(enc) == set(ENC_SHAPES), where
        for k, shp in ENC_SHAPES.items():
            assert np.shape(enc[k]) == shp, f"{where}: {k} {np.shape(enc[k])} != {shp}"
        assert "own_plan" not in enc, f"{where}: own_plan leaked into encoder inputs"
        assert np.allclose(x["head_only"]["own_plan"], lab["q9"]["traj"]), f"{where}: own_plan != Q9 label"
        assert np.all(np.isfinite(enc["det_boxes"])), where
        assert np.linalg.norm(enc["asker_state"][1, :2] - meta["asker_pos_in_question"]) < 0.2, \
            f"{where}: asker position {enc['asker_state'][1, :2]} vs question {meta['asker_pos_in_question']}"
        if meta["asker"] == "ego":
            assert np.allclose(enc["asker_state"][1], 0, atol=1e-3), where

        m = enc["det_mask"]
        dims.append(enc["det_boxes"][1, m[1], 3:5])
        no_prev += not enc["has_prev"]
        dropped += meta["n_det_dropped"]
        for q in n_obj:
            n_obj[q] += int(lab[q]["valid"].sum())
            n_unm[q] += meta["unmatched"][q]
            assert lab[f"det_{q}"].shape == (N_MAX,) and not lab[f"det_{q}"][~m[1]].any(), where
        for q in ("q5", "q7"):
            pos = lab[f"det_{q}"] == 1
            assert (lab[f"det_{q}_motion"][pos] >= 0).all() and (lab[f"det_{q}_motion"][~pos] == -1).all(), where

        y = s2[i]["encoder"]
        assert (y["det_source"][y["det_mask"]] == y["asker_id"]).all(), f"{where}: S2 kept other CAV's boxes"
        assert not y["other_cav_plan"].any(), f"{where}: S2 kept other CAV's plan"
    dt = time.time() - t0

    dims = np.concatenate(dims)
    print(f"== {split}: scenarios {sorted({data.scenario_of[t] for t, _ in data.keys})}, {len(data)} samples, "
          f"{1000 * dt / max(len(data), 1):.1f} ms/sample (incl. S2 copy)")
    print(f"   all invariants OK | first frames without t-1: {no_prev} | detections dropped (> N_MAX): {dropped}")
    print(f"   box size (current frame): median l {np.median(dims[:, 0]):.2f} m, w {np.median(dims[:, 1]):.2f} m")
    print("   label objects without a detection within 2 m: " +
          ", ".join(f"{q} {n_unm[q]}/{n_obj[q]} ({100 * n_unm[q] / max(n_obj[q], 1):.1f}%)" for q in n_obj))
    return n_obj, n_unm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--all", action="store_true", help="use every scenario of the split")
    args = ap.parse_args()
    splits = [args.split] if args.split else ["train", "val", "test"]
    for split in splits:
        scenarios = None
        if not args.all:
            full = SmallGoTData(split)
            scenarios = sorted({full.scenario_of[t] for t, _ in full.keys})[:3]
        check_split(split, scenarios)


if __name__ == "__main__":
    main()
