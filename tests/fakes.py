"""Random samples in the data pipeline's format (docs/data_interface.md), for tests only.

They let the model tests run without the 26 GB dataset. Shapes, dtypes and the label rules
(2 m detection/label matching, motion -1 for negatives, at most 3 objects) follow
``smallgot.data.dataset.SmallGoTData``; values are random.
"""

from __future__ import annotations

import math

import torch
from torch.utils.data import default_collate

N_MAX = 100
MAX_OBJ = 3
MATCH_DIST = 2.0


def _state(g: torch.Generator, origin: bool) -> torch.Tensor:
    """(2, 3) [x, y, yaw] at t-1 and t."""
    if origin:
        now = torch.zeros(3)
    else:
        now = torch.cat([torch.randn(2, generator=g) * 15, (torch.rand(1, generator=g) * 2 - 1) * math.pi])
    step = torch.rand(1, generator=g) * 1.5
    prev = now.clone()
    prev[0] -= step[0] * math.cos(now[2])
    prev[1] -= step[0] * math.sin(now[2])
    return torch.stack([prev, now])


def _plan(g: torch.Generator, state: torch.Tensor) -> torch.Tensor:
    """(6, 2) waypoints ahead of a CAV's current pose."""
    x, y, yaw = state[1]
    dist = torch.cumsum(torch.rand(6, generator=g) * 3, 0)
    return torch.stack([x + dist * torch.cos(yaw), y + dist * torch.sin(yaw)], -1)


def _object_label(g, det_xy, det_valid, k, with_motion):
    """Up to MAX_OBJ label objects placed near random current detections."""
    lab = {"pos": torch.zeros(MAX_OBJ, 2), "valid": torch.zeros(MAX_OBJ, dtype=torch.bool)}
    idx = torch.nonzero(det_valid).flatten()
    k = min(k, len(idx))
    pick = idx[torch.randperm(len(idx), generator=g)[:k]]
    lab["pos"][:k] = det_xy[pick] + torch.randn(k, 2, generator=g) * 0.3
    lab["valid"][:k] = True
    if with_motion:
        lab["motion"] = torch.zeros(MAX_OBJ, dtype=torch.long)
        lab["motion"][:k] = torch.randint(0, 4, (k,), generator=g)
        lab["future_3s"] = torch.zeros(MAX_OBJ, 2)
        lab["future_3s"][:k] = lab["pos"][:k] + torch.randn(k, 2, generator=g) * 5
    return lab


def _det_labels(lab, det_xy, det_valid, with_motion):
    out = {}
    pos = lab["pos"][lab["valid"]]
    target = torch.zeros(N_MAX, dtype=torch.long)
    motion = torch.full((N_MAX,), -1, dtype=torch.long)
    future = torch.zeros(N_MAX, 2)
    if len(pos):
        d = torch.cdist(det_xy, pos)
        near, j = d.min(dim=1)
        hit = (near < MATCH_DIST) & det_valid
        target[hit] = 1
        if with_motion:
            obj = torch.nonzero(lab["valid"]).flatten()[j]
            motion[hit] = lab["motion"][obj[hit]]
            future[hit] = lab["future_3s"][obj[hit]]
    out["det"] = target
    if with_motion:
        out["motion"], out["future_3s"] = motion, future
    return out


def make_sample(
    g: torch.Generator,
    n_det: tuple[int, int] = (6, 8),
    asker_id: int = 0,
    has_prev: bool = True,
    n_obj: int | None = None,
) -> dict:
    """One sample with ``n_det`` = (detections at t-1, detections at t)."""
    det_boxes = torch.zeros(2, N_MAX, 7)
    det_score = torch.zeros(2, N_MAX)
    det_source = torch.zeros(2, N_MAX, dtype=torch.long)
    det_mask = torch.zeros(2, N_MAX, dtype=torch.bool)
    for slot, n in enumerate(n_det):
        det_boxes[slot, :n, :2] = torch.randn(n, 2, generator=g) * 25
        det_boxes[slot, :n, 2] = torch.randn(n, generator=g) * 0.3 - 1.0
        det_boxes[slot, :n, 3:6] = torch.tensor([4.5, 1.9, 1.6]) + torch.randn(n, 3, generator=g) * 0.2
        det_boxes[slot, :n, 6] = (torch.rand(n, generator=g) * 2 - 1) * math.pi
        det_score[slot, :n] = 0.2 + torch.rand(n, generator=g) * 0.8
        det_source[slot, :n] = torch.randint(0, 2, (n,), generator=g)
        det_mask[slot, :n] = True

    ego_state, cav_state = _state(g, origin=True), _state(g, origin=False)
    asker_state, other_state = (ego_state, cav_state) if asker_id == 0 else (cav_state, ego_state)
    own_plan, other_plan = _plan(g, asker_state), _plan(g, other_state)

    det_xy, det_valid = det_boxes[1, :, :2], det_mask[1]
    k = lambda: int(torch.randint(0, MAX_OBJ + 1, (1,), generator=g)) if n_obj is None else n_obj
    labels = {}
    for q in ("q1", "q2", "q3", "q4", "q5", "q7"):
        labels[q] = _object_label(g, det_xy, det_valid, k(), with_motion=q in ("q5", "q7"))
    labels["q6"] = {
        "notable": torch.randint(0, 2, (), generator=g),
        "motion": torch.randint(0, 4, (), generator=g),
        "pos": other_state[1, :2].clone(),
        "future_3s": other_plan[-1].clone(),
    }
    labels["q8"] = {"speed": torch.randint(0, 5, (), generator=g),
                    "steer": torch.randint(0, 5, (), generator=g)}
    labels["q9"] = {"traj": own_plan.clone()}
    for q in ("q1", "q2", "q3", "q4", "q5", "q7"):
        d = _det_labels(labels[q], det_xy, det_valid, with_motion=q in ("q5", "q7"))
        labels[f"det_{q}"] = d["det"]
        if "motion" in d:
            labels[f"det_{q}_motion"], labels[f"det_{q}_future_3s"] = d["motion"], d["future_3s"]

    encoder = {
        "det_boxes": det_boxes, "det_score": det_score, "det_source": det_source, "det_mask": det_mask,
        "asker_id": torch.tensor(asker_id), "asker_state": asker_state,
        "other_cav_state": other_state, "other_cav_plan": other_plan,
        "has_prev": torch.tensor(has_prev),
    }
    meta = {"scenario": 0, "t": 0, "asker": "ego" if asker_id == 0 else "1"}
    return {"encoder": encoder, "head_only": {"own_plan": own_plan}, "labels": labels, "meta": meta}


def make_batch(
    n_dets=((6, 8), (0, 0), (12, 15)),
    asker_ids=None,
    seed: int = 0,
    **kwargs,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    asker_ids = asker_ids if asker_ids is not None else [i % 2 for i in range(len(n_dets))]
    return default_collate([make_sample(g, n, a, **kwargs) for n, a in zip(n_dets, asker_ids)])
