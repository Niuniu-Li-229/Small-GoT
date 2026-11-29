"""Read-only sanity checks on the V2V-GoT-QA data, before we fix the data interface.

Answers four questions (see plan, Week 1):
  1. Time step: how many frames apart are the 0.5 s waypoints of Q9?
  2. Coordinate frame: are CAV1's detections (npy/1/*_pred.npy) already in the ego frame?
  3. Coverage: do all frames referenced by the QA json have detection files, and a previous frame?
  4. Leakage: is the asker's own "planned future trajectory" in the questions equal to the Q9 answer?

Usage (from repo root):  python3 -I tools/check_data.py [--split test|train] [--max-frames 300]
Only reads files under Data/; writes nothing.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "Data/DMSTrack/V2V4Real/official_models"
SPLIT_DIR = {"test": "no_fusion_keep_all", "train": "train_no_fusion_keep_all"}
TRAJ_RE = re.compile(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)")


def parse_traj(text):
    return np.array([[float(x), float(y)] for x, y in TRAJ_RE.findall(text)])


def centers(corners):
    """(N, 8, 3) box corners -> (N, 2) bird's-eye-view centers."""
    return corners.reshape(-1, 8, 3).mean(axis=1)[:, :2]


def apply(T, xy):
    """Apply a 4x4 transform to (N, 2) points (z = 0)."""
    pts = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))]
    return (pts @ T.T)[:, :2]


def x1_to_x2(pose1, pose2):
    """Same convention as opencood.utils.transformation_utils.x1_to_x2."""
    return np.linalg.inv(pose2) @ pose1


def nn_dist(a, b):
    """Distance from each point in a to its nearest point in b."""
    if len(a) == 0 or len(b) == 0:
        return np.array([])
    return np.linalg.norm(a[:, None] - b[None], axis=2).min(axis=1)


def summarize(name, d):
    d = np.concatenate(d) if d else np.array([])
    if d.size == 0:
        print(f"  {name:<38} no boxes")
        return
    print(f"  {name:<38} median {np.median(d):6.2f} m   within 2 m: {np.mean(d < 2) * 100:5.1f}%   (n={d.size})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--max-frames", type=int, default=300, help="frames sampled for checks 1-2")
    args = ap.parse_args()

    npy = MODELS / SPLIT_DIR[args.split] / "npy"
    qa = json.load(open(npy / "co_llm/v2v4real_3d_grounding_qa_dataset_v2vgot.json"))
    print(f"Split: {args.split}  ({len(qa)} QA entries)  npy: {npy.relative_to(ROOT)}\n")

    frame_scn = {e["global_timestamp_index"]: e["scenario_index"] for e in qa}
    frames = sorted(frame_scn)
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(frames, size=min(args.max_frames, len(frames)), replace=False))
    pose = lambda cav, t: np.load(npy / cav / f"{t:04d}_lidar_pose.npy")
    exists = lambda cav, t: (npy / cav / f"{t:04d}_lidar_pose.npy").exists()

    # ---- 1. Time step -------------------------------------------------------
    print("1. TIME STEP: Q9 ground-truth waypoints vs. real future ego poses (ego asker)")
    q9 = {e["global_timestamp_index"]: parse_traj(e["conversations"][1]["value"])
          for e in qa if e["qa_type_id"] == 19 and e["asker_cav_id"] == "ego"}
    errs = defaultdict(list)
    for t in sample:
        if t not in q9 or len(q9[t]) != 6:
            continue
        for stride in range(1, 11):
            fut = [t + stride * (k + 1) for k in range(6)]
            if not all(exists("ego", f) and frame_scn.get(f, frame_scn[t]) == frame_scn[t] for f in fut):
                continue
            real = np.array([x1_to_x2(pose("ego", f), pose("ego", t))[:2, 3] for f in fut])
            errs[stride].append(np.linalg.norm(real - q9[t], axis=1).mean())
    for s in sorted(errs):
        print(f"  stride {s:2d} frames/waypoint: mean error {np.mean(errs[s]):6.2f} m  (n={len(errs[s])})")
    best = min(errs, key=lambda s: np.mean(errs[s]))
    print(f"  -> best stride = {best}; with 0.5 s waypoints that is {0.5 / best:.3f} s/frame ({best / 0.5:.0f} Hz)")
    speeds = [np.linalg.norm(x1_to_x2(pose("ego", t + 1), pose("ego", t))[:2, 3]) / (0.5 / best)
              for t in sample if exists("ego", t + 1) and frame_scn.get(t + 1) == frame_scn[t]]
    print(f"  ego speed with that time step: median {np.median(speeds):.1f} m/s, 95th pct {np.percentile(speeds, 95):.1f} m/s\n")

    # ---- 2. Coordinate frame of each CAV's detections -----------------------
    print("2. COORDINATE FRAME: detection centers vs. nearest GT center (GT = npy/NNNN_gt.npy)")
    d = defaultdict(list)
    tm_diff = []
    for t in sample:
        gt = centers(np.load(npy / f"{t:04d}_gt.npy"))
        p_ego, p_1 = (centers(np.load(npy / c / f"{t:04d}_pred.npy")) for c in ("ego", "1"))
        T_1_to_ego = x1_to_x2(pose("1", t), pose("ego", t))
        d["ego pred, as stored (control)"].append(nn_dist(p_ego, gt))
        d["CAV1 pred, as stored"].append(nn_dist(p_1, gt))
        d["CAV1 pred, transformed CAV1->ego"].append(nn_dist(apply(T_1_to_ego, p_1), gt))
        tm = np.load(npy / "1" / f"{t:04d}_transformation_matrix.npy")
        tm_diff.append(min(np.abs(tm - T_1_to_ego).max(), np.abs(tm - np.linalg.inv(T_1_to_ego)).max()))
    for k, v in d.items():
        summarize(k, v)
    print(f"  1/transformation_matrix vs pose-derived CAV1->ego (or inverse): max abs diff median {np.median(tm_diff):.3f}\n")

    # ---- 3. Coverage --------------------------------------------------------
    print("3. COVERAGE")
    missing = [t for t in frames for c in ("ego", "1") if not (npy / c / f"{t:04d}_pred.npy").exists()]
    no_prev = [t for t in frames if frame_scn.get(t - 1) != frame_scn[t]]
    per_scn = defaultdict(list)
    for t in frames:
        per_scn[frame_scn[t]].append(t)
    gaps = sum(1 for ts in per_scn.values() if ts[-1] - ts[0] + 1 != len(ts))
    print(f"  frames in QA: {len(frames)}   scenarios: {len(per_scn)}   scenarios with index gaps: {gaps}")
    print(f"  frames missing ego/1 pred files: {len(missing)}")
    print(f"  frames whose t-1 is not in the same scenario (no previous frame): {len(no_prev)}\n")

    # ---- 4. Leakage ---------------------------------------------------------
    print("4. LEAKAGE: asker's planned trajectory in the question vs. Q9 answer")
    q9_all = {(e["global_timestamp_index"], e["asker_cav_id"]): parse_traj(e["conversations"][1]["value"])
              for e in qa if e["qa_type_id"] == 19}
    same, total = 0, 0
    for e in qa:
        if e["qa_type_id"] != 11:
            continue
        key = (e["global_timestamp_index"], e["asker_cav_id"])
        planned = parse_traj(e["future_trajectory_str_in_ego"])
        if key in q9_all and planned.shape == q9_all[key].shape:
            total += 1
            same += np.abs(planned - q9_all[key]).max() < 0.051
    print(f"  Q1 'planned future trajectory' == Q9 ground-truth answer: {same}/{total} ({same / max(total, 1) * 100:.1f}%)")
    print("  (if ~100%: the asker's own planned trajectory must NOT be a model input)")


if __name__ == "__main__":
    main()
