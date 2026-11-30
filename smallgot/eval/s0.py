import argparse

import numpy as np

from smallgot.data import SmallGoTData
from smallgot.eval.merge import write_jsonl

FRAMES_PER_WAYPOINT = 5
NUM_WAYPOINTS = 6
POSE_KEY = {"ego": "cav_ego_lidar_pose", "1": "cav_1_lidar_pose"}


def pose(entry, cav):
    return np.array(entry[POSE_KEY[cav]], dtype=np.float64).reshape(4, 4)


def asker_positions(data, t, asker):
    cur = data.entries[(t, asker)][19]
    to_ego = np.linalg.inv(pose(cur, "ego"))
    p_t = (to_ego @ pose(cur, asker))[:2, 3]
    prev = data.entries.get((t - 1, asker))
    if prev is None or data.scenario_of.get(t - 1) != data.scenario_of[t]:
        return p_t, p_t
    return (to_ego @ pose(prev[19], asker))[:2, 3], p_t


def constant_velocity(p_prev, p_t):
    frames = np.arange(1, NUM_WAYPOINTS + 1)[:, None] * FRAMES_PER_WAYPOINT
    return p_t + frames * (p_t - p_prev)


def predict(data):
    rows = []
    for t, asker in data.keys:
        traj = constant_velocity(*asker_positions(data, t, asker))
        rows.append({"scenario": int(data.scenario_of[t]), "t": int(t), "asker": asker,
                     "answers": {"q9": {"traj": traj.tolist()}}})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="S0 constant-velocity baseline: writes test_predictions.jsonl.")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="results/s0/test_predictions.jsonl")
    args = p.parse_args(argv)
    rows = predict(SmallGoTData(args.split))
    write_jsonl(rows, args.out)
    print(f"wrote {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
