"""Synthetic samples that follow `smallgot.interface`.

Temporary: used to develop and test models before the real Dataset is ready.
The Q9 label is a noisy constant-velocity extrapolation of the ego motion, so a
model can actually learn it (useful for overfitting / sanity tests). All other
labels are random but shape-correct and mutually consistent (e.g. Q4 = Q1 | Q3).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.utils.data import Dataset

from smallgot.interface import (
    NUM_MOTION_CLASSES,
    NUM_OBJ_CLASSES,
    NUM_SPEED_CLASSES,
    NUM_STEER_CLASSES,
    NUM_WAYPOINTS,
    WAYPOINT_DT,
)

FAKE_FRAME_DT = 0.1  # assumed t-1 -> t gap for fake data only; confirm on real data


def _future(start: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """Constant-velocity waypoints [T, 2] from start [2] and velocity [2]."""
    steps = torch.arange(1, NUM_WAYPOINTS + 1, dtype=torch.float32).unsqueeze(1) * WAYPOINT_DT
    return start + steps * vel


def make_fake_sample(
    generator: torch.Generator,
    num_current: int | None = None,
    max_current: int = 20,
    with_cav: bool = True,
    sample_id: str = "fake",
) -> dict[str, Any]:
    """Build one fake sample.

    Each current-frame box gets a matching previous-frame box, so
    N = 2 * num_current.
    """
    g = generator
    if num_current is None:
        num_current = int(torch.randint(0, max_current + 1, (1,), generator=g))
    m = num_current
    n = 2 * m

    # Current-frame boxes.
    xy = (torch.rand(m, 2, generator=g) - 0.5) * 100.0
    z = torch.randn(m, 1, generator=g) * 0.2
    lwh = torch.tensor([4.5, 1.9, 1.6]) + torch.randn(m, 3, generator=g) * 0.3
    yaw = (torch.rand(m, 1, generator=g) - 0.5) * 2 * math.pi
    obj_vel = torch.cat([torch.cos(yaw), torch.sin(yaw)], dim=1) * torch.rand(m, 1, generator=g) * 15

    # Previous-frame boxes are the same objects moved back in time.
    xy_prev = xy - obj_vel * FAKE_FRAME_DT

    def box(xy_: torch.Tensor) -> torch.Tensor:
        return torch.cat([xy_, z, lwh, torch.sin(yaw), torch.cos(yaw)], dim=1)

    obj_feats = torch.cat([box(xy), box(xy_prev)], dim=0) if m else torch.zeros(0, 8)
    obj_frame = torch.cat([torch.zeros(m, dtype=torch.long), torch.ones(m, dtype=torch.long)])
    source = torch.randint(0, 2 if with_cav else 1, (m,), generator=g)
    obj_source = torch.cat([source, source])
    cls = torch.randint(0, NUM_OBJ_CLASSES, (m,), generator=g)
    obj_class = torch.cat([cls, cls])
    obj_valid = torch.ones(n, dtype=torch.bool)

    # Ego motion: ego sits at the origin, heading +x, with some speed.
    ego_vel = torch.tensor([float(torch.rand(1, generator=g)) * 15.0,
                            float(torch.randn(1, generator=g)) * 0.5])
    ego_prev = -ego_vel * FAKE_FRAME_DT
    ego_state = torch.tensor([ego_prev[0], ego_prev[1], 0.0, 1.0, ego_vel[0], ego_vel[1]])

    # Other CAV.
    cav_xy = (torch.rand(2, generator=g) - 0.5) * 60.0
    cav_yaw = float((torch.rand(1, generator=g) - 0.5) * 2 * math.pi)
    cav_state = torch.tensor([cav_xy[0], cav_xy[1], math.sin(cav_yaw), math.cos(cav_yaw)])
    cav_vel = torch.tensor([math.cos(cav_yaw), math.sin(cav_yaw)]) * float(torch.rand(1, generator=g)) * 12
    cav_plan = _future(cav_xy, cav_vel)
    if not with_cav:
        cav_state.zero_()
        cav_plan.zero_()

    # Labels for Q1-Q4 live on current-frame boxes only.
    obj_label_valid = torch.cat([torch.ones(m, dtype=torch.bool), torch.zeros(m, dtype=torch.bool)])
    q1 = (torch.rand(n, generator=g) < 0.15).float() * obj_label_valid
    q2 = (torch.rand(n, generator=g) < 0.15).float() * obj_label_valid
    q3 = (torch.rand(n, generator=g) < 0.10).float() * obj_label_valid * (1 - q1)
    q4 = torch.clamp(q1 + q3, max=1.0)

    obj_future = torch.zeros(n, NUM_WAYPOINTS, 2)
    for i in range(m):
        obj_future[i] = _future(xy[i], obj_vel[i])
    notable = q4.bool()
    motion = torch.randint(0, NUM_MOTION_CLASSES, (n,), generator=g)

    q9 = _future(torch.zeros(2), ego_vel) + torch.randn(NUM_WAYPOINTS, 2, generator=g) * 0.1

    return {
        "obj_feats": obj_feats.float(),
        "obj_frame": obj_frame,
        "obj_source": obj_source,
        "obj_class": obj_class,
        "obj_valid": obj_valid,
        "ego_state": ego_state.float(),
        "cav_state": cav_state.float(),
        "cav_plan": cav_plan.float(),
        "cav_valid": torch.tensor(with_cav),
        "obj_label_valid": obj_label_valid,
        "q1_visible": q1,
        "q2_occluding": q2,
        "q3_invisible": q3,
        "q4_notable": q4,
        "q5_traj": obj_future.clone(),
        "q5_motion": motion.clone(),
        "q5_valid": notable.clone(),
        "q6_notable": torch.tensor(float(torch.rand(1, generator=g) < 0.5) if with_cav else 0.0),
        "q6_motion": torch.randint(0, NUM_MOTION_CLASSES, (), generator=g),
        "q6_traj": cav_plan.clone().float(),
        "q6_valid": torch.tensor(with_cav),
        "q7_traj": obj_future.clone(),
        "q7_motion": motion.clone(),
        "q7_valid": notable.clone(),
        "q8_speed": torch.randint(0, NUM_SPEED_CLASSES, (), generator=g),
        "q8_steer": torch.randint(0, NUM_STEER_CLASSES, (), generator=g),
        "q9_traj": q9.float(),
        "sample_id": sample_id,
        "scene_id": "fake_scene",
        "frame_id": 0,
        "ego_cav_id": 0,
    }


class FakeDataset(Dataset):
    """Deterministic dataset of fake samples (sample i is always the same)."""

    def __init__(self, size: int = 256, max_current: int = 20, seed: int = 0) -> None:
        self.size = size
        self.max_current = max_current
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + idx)
        with_cav = bool(torch.rand(1, generator=g) < 0.9)
        return make_fake_sample(g, max_current=self.max_current, with_cav=with_cav,
                                sample_id=f"fake_{idx}")
