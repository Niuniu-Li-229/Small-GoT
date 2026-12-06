"""Adapter from the data pipeline's batches to model inputs.

The data pipeline (``smallgot.data.TorchSmallGoT``, see ``docs/data_interface.md``) gives every
sample as ``{"encoder", "head_only", "labels", "meta"}`` with all positions in the ego(t) frame
(metres, x forward, y RIGHT). This module does not change that format; it only

1. moves tensors to the target device,
2. optionally re-expresses every position and heading in the *asker's* frame at time t
   (origin = asker position, x = asker heading, y = asker's right), so that samples asked by
   CAV1 look like samples asked by the ego car, and
3. keeps the head-only inputs out of the encoder inputs: ``own_plan``, and the other CAV's
   shared plan ``other_cav_plan``. The data pipeline delivers ``other_cav_plan`` among its
   encoder inputs; it is moved to ``head_only`` here because in V2V-GoT it appears only in the
   Q6 question text (Q7 sees it only through Q6's answer).

The asker frame is a rigid transform, so distances (and hence the 2 m detection/label matching
and every L2 loss) are unchanged. ``AskerFrame.points_to_ego`` maps predictions back to the
ego(t) frame before they are handed to evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

ENCODER_KEYS = (
    "det_boxes", "det_score", "det_source", "det_mask", "asker_id",
    "asker_state", "has_prev", "other_cav_state",
)
# Added by prepare_batch: False for every sample when there is no other CAV (S2).
DERIVED_ENCODER_KEYS = ("other_cav_valid",)
HEAD_ONLY_KEYS = ("own_plan",)
# Delivered by the data pipeline under "encoder", but routed to ModelBatch.head_only.
ROUTED_KEYS = ("other_cav_plan",)
# Heads allowed to read own_plan (paper question texts; docs/data_interface.md section 5).
OWN_PLAN_HEADS = ("q1", "q3", "q4", "q5", "q7", "q8")
# Heads allowed to read the other CAV's plan (only the Q6 question text contains it).
OTHER_CAV_PLAN_HEADS = ("q6",)

# Label groups whose "pos" / "future_3s" entries are positions gated by a "valid" mask.
_MULTI_OBJECT_LABELS = ("q1", "q2", "q3", "q4", "q5", "q7")


def wrap_angle(a: Tensor) -> Tensor:
    """Wrap angles to (-pi, pi]."""
    return torch.atan2(torch.sin(a), torch.cos(a))


@dataclass
class AskerFrame:
    """Rigid 2D transform between the ego(t) frame and the asker(t) frame, one per sample.

    ``origin`` is the asker's position and ``yaw`` its heading at time t, both in ego(t)
    coordinates. Yaw follows the data convention ``atan2(dy, dx)`` in those coordinates.
    """

    origin: Tensor  # (B, 2)
    yaw: Tensor  # (B,)

    @classmethod
    def from_asker_state(cls, asker_state: Tensor) -> AskerFrame:
        """asker_state: (B, 2, 3) with slot 1 = time t, columns [x, y, yaw]."""
        return cls(origin=asker_state[:, 1, :2], yaw=asker_state[:, 1, 2])

    @classmethod
    def identity(cls, batch_size: int, device: torch.device | str | None = None) -> AskerFrame:
        return cls(origin=torch.zeros(batch_size, 2, device=device),
                   yaw=torch.zeros(batch_size, device=device))

    def _expand(self, xy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (xy.shape[0],) + (1,) * (xy.dim() - 2)
        cos = torch.cos(self.yaw).view(shape)
        sin = torch.sin(self.yaw).view(shape)
        return self.origin.view(*shape, 2), cos, sin

    def points_to_local(self, xy: Tensor) -> Tensor:
        """(B, ..., 2) ego(t) points -> asker(t) frame."""
        origin, cos, sin = self._expand(xy)
        d = xy - origin
        return torch.stack([d[..., 0] * cos + d[..., 1] * sin,
                            -d[..., 0] * sin + d[..., 1] * cos], dim=-1)

    def points_to_ego(self, xy: Tensor) -> Tensor:
        """(B, ..., 2) asker(t) points -> ego(t) frame."""
        origin, cos, sin = self._expand(xy)
        return torch.stack([xy[..., 0] * cos - xy[..., 1] * sin,
                            xy[..., 0] * sin + xy[..., 1] * cos], dim=-1) + origin

    def yaw_to_local(self, yaw: Tensor) -> Tensor:
        shape = (yaw.shape[0],) + (1,) * (yaw.dim() - 1)
        return wrap_angle(yaw - self.yaw.view(shape))

    def yaw_to_ego(self, yaw: Tensor) -> Tensor:
        shape = (yaw.shape[0],) + (1,) * (yaw.dim() - 1)
        return wrap_angle(yaw + self.yaw.view(shape))

    def to(self, device: torch.device | str) -> AskerFrame:
        return AskerFrame(self.origin.to(device), self.yaw.to(device))


@dataclass
class ModelBatch:
    """Model-ready batch. All positions are in ``frame``'s local coordinates."""

    encoder: dict[str, Tensor]
    head_only: dict[str, Tensor]
    labels: dict[str, Any] | None
    frame: AskerFrame
    meta: dict[str, Any] | None = None

    @property
    def batch_size(self) -> int:
        return self.encoder["det_boxes"].shape[0]

    @property
    def device(self) -> torch.device:
        return self.encoder["det_boxes"].device


def _to_device(x: Any, device: torch.device | str | None) -> Any:
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.to(device) if device is not None else x
    return x


def _masked(new: Tensor, old: Tensor, mask: Tensor) -> Tensor:
    """Use ``new`` where mask is True, keep ``old`` (padding) elsewhere."""
    while mask.dim() < new.dim():
        mask = mask.unsqueeze(-1)
    return torch.where(mask, new, old)


def _state_to_local(frame: AskerFrame, state: Tensor) -> Tensor:
    """(B, T, 3) [x, y, yaw] states -> local frame."""
    return torch.cat([frame.points_to_local(state[..., :2]),
                      frame.yaw_to_local(state[..., 2]).unsqueeze(-1)], dim=-1)


def _encoder_to_local(frame: AskerFrame, enc: dict[str, Tensor], other_cav: bool) -> dict[str, Tensor]:
    out = dict(enc)
    boxes, mask = enc["det_boxes"], enc["det_mask"]
    local = torch.cat([frame.points_to_local(boxes[..., :2]), boxes[..., 2:6],
                       frame.yaw_to_local(boxes[..., 6]).unsqueeze(-1)], dim=-1)
    out["det_boxes"] = _masked(local, boxes, mask)
    out["asker_state"] = _state_to_local(frame, enc["asker_state"])
    if other_cav:
        out["other_cav_state"] = _state_to_local(frame, enc["other_cav_state"])
    return out


def _labels_to_local(frame: AskerFrame, labels: dict[str, Any]) -> dict[str, Any]:
    out = dict(labels)
    for q in _MULTI_OBJECT_LABELS:
        lab = dict(labels[q])
        for key in ("pos", "future_3s"):
            if key in lab:
                lab[key] = _masked(frame.points_to_local(lab[key]), lab[key], lab["valid"])
        out[q] = lab
    q6 = dict(labels["q6"])
    for key in ("pos", "future_3s"):
        q6[key] = frame.points_to_local(q6[key])
    out["q6"] = q6
    out["q9"] = {**labels["q9"], "traj": frame.points_to_local(labels["q9"]["traj"])}
    for q in ("q5", "q7"):
        key = f"det_{q}_future_3s"
        if key in labels:
            out[key] = _masked(frame.points_to_local(labels[key]), labels[key], labels[f"det_{q}"] > 0)
    return out


def prepare_batch(
    batch: dict[str, Any],
    device: torch.device | str | None = None,
    asker_frame: bool = True,
    other_cav: bool = True,
) -> ModelBatch:
    """Turn a collated data-pipeline batch into a ``ModelBatch``.

    Args:
        batch: output of ``DataLoader(TorchSmallGoT(...))``.
        device: target device (None keeps tensors where they are).
        asker_frame: express positions in the asker(t) frame (True) or keep ego(t) (False).
        other_cav: False for S2 (own sensors only), where the data pipeline zeroes the other
            CAV's state and plan; those zeros are then kept instead of being transformed.
    """
    leaked = set(batch["encoder"]) & set(HEAD_ONLY_KEYS)
    if leaked:
        raise ValueError(f"head-only inputs found among encoder inputs: {sorted(leaked)}")
    enc = _to_device({k: batch["encoder"][k] for k in ENCODER_KEYS}, device)
    head_only = _to_device({**{k: batch["head_only"][k] for k in HEAD_ONLY_KEYS},
                            **{k: batch["encoder"][k] for k in ROUTED_KEYS}}, device)
    labels = _to_device(batch.get("labels"), device)
    b = enc["det_boxes"].shape[0]

    if asker_frame:
        frame = AskerFrame.from_asker_state(enc["asker_state"])
        enc = _encoder_to_local(frame, enc, other_cav)
        head_only = {"own_plan": frame.points_to_local(head_only["own_plan"]),
                     "other_cav_plan": (frame.points_to_local(head_only["other_cav_plan"]) if other_cav
                                        else head_only["other_cav_plan"])}
        if labels is not None:
            labels = _labels_to_local(frame, labels)
    else:
        frame = AskerFrame.identity(b, enc["det_boxes"].device)
    enc["other_cav_valid"] = torch.full((b,), other_cav, dtype=torch.bool, device=enc["det_boxes"].device)
    return ModelBatch(encoder=enc, head_only=head_only, labels=labels, frame=frame,
                      meta=batch.get("meta"))
