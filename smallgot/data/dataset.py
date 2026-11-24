"""Small-GoT dataset (numpy only; see torch_dataset.py for the PyTorch wrapper).

One sample = (frame t, asker CAV). Each sample is a dict with four parts:

  encoder    inputs to the SHARED encoder (identical for S1-S5; S2 uses own_sensors_only=True)
  head_only  {'own_plan'}: asker's own planned trajectory == Q9 label.
             Only for heads Q1/Q3/Q4/Q5/Q7/Q8. NEVER feed it to the encoder.
  labels     per-node labels q1..q9 (qa_parser) + per-detection labels det_q1..det_q7
  meta       scenario / frame / asker / bookkeeping, not a model input

Shapes and meanings: docs/data_interface.md sections 4 and 6.
"""
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import corners_to_boxes, transform_corners, x1_to_x2, yaw_of
from .qa_parser import MAX_OBJ, parse_points, parse_sample

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "Data/DMSTrack/V2V4Real/official_models"
SPLIT_DIR = {"train": "train_no_fusion_keep_all", "val": "train_no_fusion_keep_all", "test": "no_fusion_keep_all"}
QA_FILE = "co_llm/v2v4real_3d_grounding_qa_dataset_v2vgot.json"

N_MAX = 100              # detection slots per frame (both CAVs); observed max 39 + 44 per CAV
MATCH_DIST = 2.0         # metres; a detection within this of a label object is a positive
VAL_SCENARIOS = [1, 17, 20, 24]  # from the train split; reproduce with tools/pick_val_scenarios.py
CAVS = ("ego", "1")      # det_source / asker_id: 0 = ego, 1 = CAV1


class SmallGoTData:
    """Indexable dataset. data[i] -> sample dict (numpy arrays)."""

    def __init__(self, split="train", scenarios=None, own_sensors_only=False, root=ROOT):
        if split not in SPLIT_DIR:
            raise ValueError(f"split must be one of {list(SPLIT_DIR)}")
        self.split = split
        self.own_sensors_only = own_sensors_only
        self.npy = Path(root) / "Data/DMSTrack/V2V4Real/official_models" / SPLIT_DIR[split] / "npy"

        qa = json.load(open(self.npy / QA_FILE))
        self.entries = defaultdict(dict)       # (t, asker) -> {qa_type_id: entry}
        self.scenario_of = {}                  # t -> scenario_index
        for e in qa:
            t = e["global_timestamp_index"]
            self.entries[(t, e["asker_cav_id"])][e["qa_type_id"]] = e
            self.scenario_of[t] = e["scenario_index"]

        keep = set(self.scenario_of.values())
        if split == "train":
            keep -= set(VAL_SCENARIOS)
        elif split == "val":
            keep &= set(VAL_SCENARIOS)
        if scenarios is not None:
            keep &= set(scenarios)
        self.keys = sorted(k for k in self.entries if self.scenario_of[k[0]] in keep)

    def __len__(self):
        return len(self.keys)

    # ---------------------------------------------------------------- loading
    @lru_cache(maxsize=4096)
    def _pose(self, cav, t):
        return np.load(self.npy / cav / f"{t:04d}_lidar_pose.npy").astype(np.float64)

    @lru_cache(maxsize=2048)
    def _detections(self, t, ref_t):
        """Both CAVs' detections at frame t, expressed in the ego(ref_t) frame.
        Stored boxes at frame t are already in ego(t) (verified), so only t != ref_t needs a transform."""
        T = x1_to_x2(self._pose("ego", t), self._pose("ego", ref_t))
        boxes, scores, source = [], [], []
        for s, cav in enumerate(CAVS):
            corners = np.load(self.npy / cav / f"{t:04d}_pred.npy")
            if t != ref_t:
                corners = transform_corners(T, corners)
            boxes.append(corners_to_boxes(corners))
            scores.append(np.load(self.npy / cav / f"{t:04d}_pred_score.npy").astype(np.float32))
            source.append(np.full(len(corners), s, np.int64))
        return np.concatenate(boxes), np.concatenate(scores), np.concatenate(source)

    def _state(self, cav, t, ref_t):
        """[x, y, yaw] of a CAV at frame t in the ego(ref_t) frame."""
        T = x1_to_x2(self._pose(cav, t), self._pose("ego", ref_t))
        return np.array([T[0, 3], T[1, 3], yaw_of(T)], np.float32)

    # ---------------------------------------------------------------- sample
    def __getitem__(self, i):
        t, asker = self.keys[i]
        entries = self.entries[(t, asker)]
        asker_id = CAVS.index(asker)
        other = CAVS[1 - asker_id]
        has_prev = self.scenario_of.get(t - 1) == self.scenario_of[t]
        t_prev = t - 1 if has_prev else t

        # ---- encoder inputs
        det_boxes = np.zeros((2, N_MAX, 7), np.float32)
        det_score = np.zeros((2, N_MAX), np.float32)
        det_source = np.zeros((2, N_MAX), np.int64)
        det_mask = np.zeros((2, N_MAX), bool)
        n_dropped = 0
        for slot, tt in enumerate((t_prev, t)):
            b, s, src = self._detections(tt, t)
            if self.own_sensors_only:
                b, s, src = b[src == asker_id], s[src == asker_id], src[src == asker_id]
            if len(b) > N_MAX:  # keep highest scores; never happened on the real data so far
                order = np.argsort(-s)[:N_MAX]
                n_dropped += len(b) - N_MAX
                b, s, src = b[order], s[order], src[order]
            k = len(b)
            det_boxes[slot, :k], det_score[slot, :k], det_source[slot, :k], det_mask[slot, :k] = b, s, src, True

        labels, own_plan, asker_pos = parse_sample(entries)
        other_entries = self.entries.get((t, other))
        other_plan = np.zeros((6, 2), np.float32)
        if other_entries is not None:
            other_plan = parse_points(other_entries[11]["future_trajectory_str_in_ego"])

        encoder = {
            "det_boxes": det_boxes, "det_score": det_score, "det_source": det_source, "det_mask": det_mask,
            "asker_id": np.int64(asker_id),
            "asker_state": np.stack([self._state(asker, t_prev, t), self._state(asker, t, t)]),
            "other_cav_state": np.stack([self._state(other, t_prev, t), self._state(other, t, t)]),
            "other_cav_plan": other_plan,
            "has_prev": np.bool_(has_prev),
        }
        if self.own_sensors_only:  # S2: no information shared by the other CAV
            encoder["other_cav_state"] = np.zeros_like(encoder["other_cav_state"])
            encoder["other_cav_plan"] = np.zeros_like(encoder["other_cav_plan"])

        # ---- per-detection labels on the current frame (slot 1)
        det_xy = det_boxes[1, :, :2]
        unmatched = {}
        for q in (1, 2, 3, 4, 5, 7):
            lab = labels[f"q{q}"]
            pos, valid = lab["pos"][lab["valid"]], np.flatnonzero(lab["valid"])
            target = np.zeros(N_MAX, np.int64)
            nearest = np.full(N_MAX, -1, np.int64)
            if len(pos):
                d = np.linalg.norm(det_xy[:, None] - pos[None], axis=2)   # (N_MAX, n_obj)
                hit = (d.min(axis=1) < MATCH_DIST) & det_mask[1]
                target[hit] = 1
                nearest[hit] = valid[d[hit].argmin(axis=1)]
                unmatched[f"q{q}"] = int(sum(not (hit & (d[:, j] < MATCH_DIST)).any() for j in range(len(pos))))
            else:
                unmatched[f"q{q}"] = 0
            labels[f"det_q{q}"] = target
            if q in (5, 7):  # motion class and 3 s position for positive detections
                motion = np.full(N_MAX, -1, np.int64)
                future = np.zeros((N_MAX, 2), np.float32)
                motion[nearest >= 0] = lab["motion"][nearest[nearest >= 0]]
                future[nearest >= 0] = lab["future_3s"][nearest[nearest >= 0]]
                labels[f"det_q{q}_motion"], labels[f"det_q{q}_future_3s"] = motion, future

        meta = {
            "scenario": int(self.scenario_of[t]), "t": int(t), "asker": asker,
            "asker_pos_in_question": asker_pos, "n_det_dropped": n_dropped, "unmatched": unmatched,
            "max_obj": MAX_OBJ,
        }
        return {"encoder": encoder, "head_only": {"own_plan": own_plan}, "labels": labels, "meta": meta}

    def raw_entries(self, i):
        """Original json entries {qa_type_id: entry} of sample i (needed to write merge.jsonl for official eval)."""
        return self.entries[self.keys[i]]
