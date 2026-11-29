"""Read-only checks on the V2V-GoT-QA *labels* (companion to tools/check_data.py).

Verifies every label fact stated in docs/data_interface.md:
  A. answer formats: max objects per answer, waypoints per trajectory, motion words
  B. label encodings: Q8 idx fields vs text, Q5 motion word vs qa_sub_type, Q6 '%s' bug
  C. graph facts: Q4 == Q1 U Q3, other CAV's plan source
  D. geometry: answer positions are GT centers; Q5 single waypoint is at 3.0 s;
     t-1 boxes are in ego(t-1) frame; detection counts and scores; y-axis direction
  E. class distributions (Q8 speed / steering)

Usage (from repo root):  python3 -I tools/check_labels.py [--split test|train]
Only reads files under Data/; writes nothing. Needs numpy only.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "Data/DMSTrack/V2V4Real/official_models"
SPLIT_DIR = {"test": "no_fusion_keep_all", "train": "train_no_fusion_keep_all"}
PT = re.compile(r"\((-?[\d.]+),\s*(-?[\d.]+)\)")
MOTION = ["moving forward", "turning left", "turning right", "staying at the same location"]
SPEED = ["fast", "moderate", "slow", "very slow", "stop"]
STEER = ["left", "slightly left", "straight", "slightly right", "right"]


def pts(text):
    return np.array([[float(x), float(y)] for x, y in PT.findall(text)]).reshape(-1, 2)


def centers(corners):
    return corners.reshape(-1, 8, 3).mean(axis=1)[:, :2]


def x1_to_x2(pose1, pose2):
    return np.linalg.inv(pose2) @ pose1


def move(T, xy):
    return (np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ T.T)[:, :2]


def ok(cond):
    return "OK " if cond else "!! "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], default="test")
    args = ap.parse_args()

    npy = MODELS / SPLIT_DIR[args.split] / "npy"
    qa = json.load(open(npy / "co_llm/v2v4real_3d_grounding_qa_dataset_v2vgot.json"))
    load = lambda rel: np.load(npy / rel)
    pose = lambda cav, t: load(f"{cav}/{t:04d}_lidar_pose.npy")
    scn = {e["global_timestamp_index"]: e["scenario_index"] for e in qa}
    by = defaultdict(dict)  # (t, asker) -> {qa_type_id: entry}
    for e in qa:
        by[(e["global_timestamp_index"], e["asker_cav_id"])][e["qa_type_id"]] = e
    ans = lambda k, q: by[k][q]["conversations"][1]["value"]
    n = len(by)
    print(f"Split: {args.split}   samples (frame x asker): {n}\n")

    # ---- A. answer formats ---------------------------------------------------
    print("A. ANSWER FORMATS")
    for q in range(11, 20):
        nobj = [len(re.findall(r"(?:car|CAV_\w+) (?:is )?at \(", ans(k, q))) for k in by]
        trajs = [len(PT.findall(t)) for k in by for t in re.findall(r"trajectory is \[([^\]]*)\]", ans(k, q))]
        line = f"  Q{q - 10}: objects per answer {min(nobj)}-{max(nobj)}"
        if trajs:
            line += f" | waypoints per trajectory: {sorted(set(trajs))}"
        print(line)
    words = Counter(w for k in by for q in (15, 16, 17)
                    for w in re.findall(r"\) (" + "|".join(MOTION) + r")\.", ans(k, q)))
    print(f"  motion words (Q5/Q6/Q7): {dict(words)}\n")

    # ---- B. label encodings --------------------------------------------------
    print("B. LABEL ENCODINGS")
    q8_bad = sum(not (SPEED[by[k][18]["suggested_speed_idx"]] in ans(k, 18)
                      and f"steering setting is: {STEER[by[k][18]['suggested_steering_idx']]}." in ans(k, 18)
                      and by[k][18]["qa_sub_type"] == 5 * by[k][18]["suggested_speed_idx"] + by[k][18]["suggested_steering_idx"])
                 for k in by)
    print(f"  {ok(q8_bad == 0)}Q8 idx fields match text, qa_sub_type == speed*5+steer: mismatches {q8_bad}")
    mot_bad = 0
    for k in by:
        ws = re.findall(r"\) (" + "|".join(MOTION) + r")\.", ans(k, 15))
        codes = [c for c in by[k][15]["qa_sub_type"] if c != -1]
        mot_bad += [MOTION.index(w) for w in ws] != [int(c) for c in codes]
    print(f"  {ok(mot_bad == 0)}Q5 motion word index == qa_sub_type (0 fwd, 1 left, 2 right, 3 stay): mismatches {mot_bad}")
    bug = sum(ans(k, 16).count("%s") for k in by)
    unparsable = sum(("is a notable" in ans(k, 16)) == ("not notable" in ans(k, 16)) for k in by)
    print(f"  Q6 answers containing '%s' bug: {bug}   | notable/not-notable undecidable: {unparsable}\n")

    # ---- C. graph facts ------------------------------------------------------
    print("C. GRAPH FACTS")
    as_set = lambda text: set(map(tuple, pts(text)))
    union_eq = sum(as_set(ans(k, 11)) | as_set(ans(k, 13)) == as_set(ans(k, 14)) for k in by)
    print(f"  {ok(union_eq == n)}Q4 == Q1 U Q3: {union_eq}/{n}")
    plan_eq = 0
    for (t, asker), qs in by.items():
        m = re.search(r"Its planned future trajectory is (\[[^\]]*\])", qs[16]["conversations"][0]["value"])
        other = by[(t, "1" if asker == "ego" else "ego")][11]["future_trajectory_str_in_ego"]
        plan_eq += m is not None and m.group(1) == other
    print(f"  {ok(plan_eq == n)}other CAV's plan (Q6 question) == other asker's future_trajectory_str_in_ego: {plan_eq}/{n}\n")

    # ---- D. geometry ---------------------------------------------------------
    print("D. GEOMETRY (subsampled frames)")
    d_gt, d_det = [], []
    for (t, _), qs in by.items():
        if t % 7:
            continue
        gt = centers(load(f"{t:04d}_gt.npy"))
        det = np.r_[centers(load(f"ego/{t:04d}_pred.npy")), centers(load(f"1/{t:04d}_pred.npy"))]
        for q in (11, 12, 13, 14):
            P = pts(qs[q]["conversations"][1]["value"])
            if len(P):
                d_gt += list(np.linalg.norm(P[:, None] - gt[None], axis=2).min(1))
                d_det += list(np.linalg.norm(P[:, None] - det[None], axis=2).min(1))
    d_gt, d_det = np.array(d_gt), np.array(d_det)
    print(f"  Q1-Q4 answer position -> nearest GT center: median {np.median(d_gt):.2f} m "
          f"| nearest detection: median {np.median(d_det):.2f} m, within 2 m {np.mean(d_det < 2) * 100:.0f}%")

    err = defaultdict(list)
    obj_re = r"at \((-?[\d.]+),(-?[\d.]+)\)[^.]*\. The predicted future trajectory is \[\((-?[\d.]+),(-?[\d.]+)\)\]"
    for (t, _), qs in by.items():
        if t % 5:
            continue
        gt, gid = centers(load(f"{t:04d}_gt.npy")), load(f"{t:04d}_gt_object_id.npy")
        for x, y, fx, fy in re.findall(obj_re, qs[15]["conversations"][1]["value"]):
            oid = gid[np.linalg.norm(gt - [float(x), float(y)], axis=1).argmin()]
            for k in (10, 20, 30):
                f = t + k
                if scn.get(f) != scn[t]:
                    continue
                fid = list(load(f"{f:04d}_gt_object_id.npy"))
                if oid in fid:
                    p = centers(load(f"{f:04d}_gt.npy"))[fid.index(oid)][None]
                    p = move(x1_to_x2(pose("ego", f), pose("ego", t)), p)[0]
                    err[k].append(np.linalg.norm(p - [float(fx), float(fy)]))
    print("  Q5 single waypoint vs same GT object at future time: " +
          ", ".join(f"{k / 10:.0f} s -> {np.median(v):.2f} m" for k, v in sorted(err.items())))

    # t-1 frame: use objects labelled "staying at the same location" (static in the world) in frames
    # where the ego car moves. If t-1 boxes are stored in ego(t-1), their displacement as stored equals
    # the ego motion and drops to ~0 after the ego(t-1)->ego(t) transform. (Comparing ALL objects is
    # misleading: cars driving alongside the ego car look static when NOT transformed.)
    a_raw, a_tf, ego_mv = [], [], []
    stay = r"at \((-?[\d.]+),(-?[\d.]+)\) staying at the same location"
    for (t, asker), qs in by.items():
        if asker != "ego" or scn.get(t - 1) != scn[t]:
            continue
        T = x1_to_x2(pose("ego", t - 1), pose("ego", t))
        if np.linalg.norm(T[:2, 3]) < 0.5:
            continue
        g1, i1 = centers(load(f"{t:04d}_gt.npy")), list(load(f"{t:04d}_gt_object_id.npy"))
        g0, i0 = centers(load(f"{t - 1:04d}_gt.npy")), list(load(f"{t - 1:04d}_gt_object_id.npy"))
        for x, y in re.findall(stay, qs[15]["conversations"][1]["value"]):
            j = np.linalg.norm(g1 - [float(x), float(y)], axis=1).argmin()
            if i1[j] in i0:
                p = g0[i0.index(i1[j])][None]
                a_raw.append(np.linalg.norm(p[0] - g1[j]))
                a_tf.append(np.linalg.norm(move(T, p)[0] - g1[j]))
                ego_mv.append(np.linalg.norm(T[:2, 3]))
    print(f"  static objects while ego moves (n={len(a_raw)}): ego moved {np.median(ego_mv):.2f} m | displacement "
          f"as stored {np.median(a_raw):.2f} m | after ego(t-1)->ego(t) {np.median(a_tf):.2f} m")
    print(f"  {ok(np.median(a_tf) < 0.3 < np.median(a_raw))}t-1 boxes are stored in ego(t-1) and need the transform")

    frames = sorted(scn)
    cnt = [len(load(f"{c}/{t:04d}_pred.npy")) for c in ("ego", "1") for t in frames]
    sc = np.concatenate([load(f"{c}/{t:04d}_pred_score.npy") for c in ("ego", "1") for t in frames[::10]])
    print(f"  detections per CAV per frame: median {int(np.median(cnt))}, max {max(cnt)} | score min {sc.min():.2f}")

    end_y = defaultdict(list)
    for (t, asker), qs in by.items():
        if asker == "ego":
            end_y[qs[18]["suggested_steering_idx"]].append(pts(ans((t, asker), 19))[-1, 1])
    print("  y-axis: Q9 final waypoint y by Q8 steering label (ego asker): " +
          ", ".join(f"{STEER[s]} {np.mean(v):+.1f} m (n={len(v)})" for s, v in sorted(end_y.items())))
    left = [y for s in (0, 1) for y in end_y.get(s, [])]
    right = [y for s in (3, 4) for y in end_y.get(s, [])]
    if left and right:
        print(f"  -> y axis points to the {'LEFT' if np.mean(left) > np.mean(right) else 'RIGHT'} of the ego car\n")

    # ---- E. class distributions ---------------------------------------------
    print("E. Q8 CLASS DISTRIBUTION")
    for name, field, names in (("speed", "suggested_speed_idx", SPEED), ("steer", "suggested_steering_idx", STEER)):
        c = Counter(by[k][18][field] for k in by)
        print(f"  {name}: " + ", ".join(f"{names[i]} {c[i] / n * 100:.0f}%" for i in range(5)))


if __name__ == "__main__":
    main()
