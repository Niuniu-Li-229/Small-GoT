"""Shared data contract between the data pipeline, the models, and evaluation.

This module is the single source of truth for what one training/testing sample
looks like. `docs/interface.md` describes the same contract in prose. Any change
here must be agreed by the whole team (data, model, experiments, evaluation).

Conventions
-----------
* One sample = one V2V4Real frame seen from one asking CAV ("ego").
* All coordinates are in the ego frame at the current timestep, in meters
  (x forward, y left). This includes boxes from the previous frame and from
  the other CAV.
* `N` is the number of detected boxes in the sample (current + previous frame,
  both CAVs). It varies per sample; batches are padded to the max `N`.
* `T` = NUM_WAYPOINTS future waypoints, WAYPOINT_DT seconds apart.
* Boolean `*_valid` tensors are True for real entries and False for padding or
  missing labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_WAYPOINTS = 6  # 3 s horizon
WAYPOINT_DT = 0.5  # seconds between future waypoints

NUM_FRAMES = 2  # 0 = current frame t, 1 = previous frame t-1
NUM_SOURCES = 2  # 0 = detected by the ego CAV, 1 = detected by the other CAV
NUM_OBJ_CLASSES = 4  # TBD after inspecting the data; 0 = car

NUM_MOTION_CLASSES = 4  # 0 forward, 1 turn left, 2 turn right, 3 stationary
NUM_SPEED_CLASSES = 5  # 0 fast, 1 moderate, 2 slow, 3 very slow, 4 stop
NUM_STEER_CLASSES = 5  # 0 left, 1 slightly left, 2 straight, 3 slightly right, 4 right

# Feature layouts. Names starting with "sin_"/"cos_" are unitless; all other
# entries are in meters or m/s and get rescaled inside the model.
OBJ_FEAT_NAMES = ("x", "y", "z", "l", "w", "h", "sin_yaw", "cos_yaw")
EGO_STATE_NAMES = ("x_prev", "y_prev", "sin_dyaw", "cos_dyaw", "vx", "vy")
CAV_STATE_NAMES = ("x", "y", "sin_yaw", "cos_yaw")

OBJ_FEAT_DIM = len(OBJ_FEAT_NAMES)
EGO_STATE_DIM = len(EGO_STATE_NAMES)
CAV_STATE_DIM = len(CAV_STATE_NAMES)

# Symbolic dimension names used in FIELDS shapes.
N = "N"
T = NUM_WAYPOINTS


@dataclass(frozen=True)
class FieldSpec:
    """Shape (without the batch dim), dtype, and role of one sample field."""

    shape: tuple[int | str, ...]
    dtype: torch.dtype
    group: str  # "input", "label", or "mask"
    description: str
    required: bool = True


FIELDS: dict[str, FieldSpec] = {
    # ----------------------------- inputs ---------------------------------
    "obj_feats": FieldSpec((N, OBJ_FEAT_DIM), torch.float32, "input",
                           "Box parameters per detection, see OBJ_FEAT_NAMES."),
    "obj_frame": FieldSpec((N,), torch.long, "input",
                           "0 = current frame t, 1 = previous frame t-1."),
    "obj_source": FieldSpec((N,), torch.long, "input",
                            "Which CAV detected the box: 0 = ego, 1 = other CAV."),
    "obj_class": FieldSpec((N,), torch.long, "input", "Object class id."),
    "obj_valid": FieldSpec((N,), torch.bool, "mask", "True for real boxes, False for padding."),
    "ego_state": FieldSpec((EGO_STATE_DIM,), torch.float32, "input",
                           "Ego motion summary, see EGO_STATE_NAMES."),
    "cav_state": FieldSpec((CAV_STATE_DIM,), torch.float32, "input",
                           "Other CAV current pose in the ego frame."),
    "cav_plan": FieldSpec((T, 2), torch.float32, "input",
                          "Planned future waypoints shared by the other CAV."),
    "cav_valid": FieldSpec((), torch.bool, "mask", "False if no other CAV is present."),
    "ego_ref_plan": FieldSpec((T, 2), torch.float32, "input",
                              "OPEN QUESTION: ego reference plan from the Q1/Q3/Q4 question "
                              "text. May leak the Q9 answer; unused by default.",
                              required=False),
    # ----------------------------- labels ---------------------------------
    "obj_label_valid": FieldSpec((N,), torch.bool, "mask",
                                 "Boxes that carry Q1-Q4 labels (current-frame, matched)."),
    "q1_visible": FieldSpec((N,), torch.float32, "label", "Q1: visible notable object (0/1)."),
    "q2_occluding": FieldSpec((N,), torch.float32, "label", "Q2: occluding object (0/1)."),
    "q3_invisible": FieldSpec((N,), torch.float32, "label", "Q3: invisible notable object (0/1)."),
    "q4_notable": FieldSpec((N,), torch.float32, "label", "Q4: overall notable object (0/1)."),
    "q5_traj": FieldSpec((N, T, 2), torch.float32, "label", "Q5: predicted trajectory per object."),
    "q5_motion": FieldSpec((N,), torch.long, "label", "Q5: motion class per object."),
    "q5_valid": FieldSpec((N,), torch.bool, "mask", "Objects that have Q5 labels."),
    "q6_notable": FieldSpec((), torch.float32, "label", "Q6: other CAV is a notable object (0/1)."),
    "q6_motion": FieldSpec((), torch.long, "label", "Q6: motion class of the other CAV."),
    "q6_traj": FieldSpec((T, 2), torch.float32, "label", "Q6: predicted trajectory of the other CAV."),
    "q6_valid": FieldSpec((), torch.bool, "mask", "Sample has a Q6 label."),
    "q7_traj": FieldSpec((N, T, 2), torch.float32, "label", "Q7: merged trajectory per object."),
    "q7_motion": FieldSpec((N,), torch.long, "label", "Q7: merged motion class per object."),
    "q7_valid": FieldSpec((N,), torch.bool, "mask", "Objects that have Q7 labels."),
    "q8_speed": FieldSpec((), torch.long, "label", "Q8: suggested speed class."),
    "q8_steer": FieldSpec((), torch.long, "label", "Q8: suggested steering class."),
    "q9_traj": FieldSpec((T, 2), torch.float32, "label", "Q9: suggested ego trajectory."),
}

# Non-tensor metadata kept as Python lists in a batch. Needed to map model
# outputs back to the official evaluation format.
META_FIELDS = ("sample_id", "scene_id", "frame_id", "ego_cav_id")

PER_OBJECT_FIELDS = tuple(k for k, s in FIELDS.items() if s.shape and s.shape[0] == N)


class InterfaceError(ValueError):
    """Raised when a sample or batch does not match the contract."""


def _check_tensor(name: str, value: Any, expected: tuple[int, ...], spec: FieldSpec) -> None:
    if not isinstance(value, torch.Tensor):
        raise InterfaceError(f"{name}: expected torch.Tensor, got {type(value).__name__}")
    if value.dtype != spec.dtype:
        raise InterfaceError(f"{name}: expected dtype {spec.dtype}, got {value.dtype}")
    if tuple(value.shape) != expected:
        raise InterfaceError(f"{name}: expected shape {expected}, got {tuple(value.shape)}")


def _resolve(shape: tuple[int | str, ...], n: int) -> tuple[int, ...]:
    return tuple(n if d == N else d for d in shape)


def validate_sample(sample: Mapping[str, Any]) -> None:
    """Check one unbatched sample against FIELDS. Raises InterfaceError."""
    if "obj_feats" not in sample:
        raise InterfaceError("missing required field: obj_feats")
    n = sample["obj_feats"].shape[0]
    for name, spec in FIELDS.items():
        if name not in sample:
            if spec.required:
                raise InterfaceError(f"missing required field: {name}")
            continue
        _check_tensor(name, sample[name], _resolve(spec.shape, n), spec)


def validate_batch(batch: Mapping[str, Any]) -> None:
    """Check a collated batch: same as validate_sample with a leading batch dim."""
    if "obj_feats" not in batch:
        raise InterfaceError("missing required field: obj_feats")
    b, n = batch["obj_feats"].shape[:2]
    for name, spec in FIELDS.items():
        if name not in batch:
            if spec.required:
                raise InterfaceError(f"missing required field: {name}")
            continue
        _check_tensor(name, batch[name], (b, *_resolve(spec.shape, n)), spec)
    for name in META_FIELDS:
        if name in batch and len(batch[name]) != b:
            raise InterfaceError(f"{name}: expected {b} entries, got {len(batch[name])}")
