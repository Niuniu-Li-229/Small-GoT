"""S3: Small-GoT.

The shared scene encoder (identical to S1) followed by nine heads wired as the
V2V-GoT graph-of-thoughts (paper Fig. 4a):

    Q2 -> Q3;  Q1 + Q3 -> Q4;  Q4 -> Q5;  Q4 + CAV plan -> Q6;
    Q5 + Q6 -> Q7;  Q7 -> Q8;  Q8 -> Q9

A parent's answer is passed to its children as numbers ("context"):
* per-object yes/no answers (Q1-Q4) as one value per object, plus a pooled
  embedding of the selected objects and their count, so a child can see
  *where* the selected objects are (e.g. Q3 needs to know where occluders are);
* trajectories relative to each object's current position, motion classes as
  one-hot / probabilities;
* Q8 as speed / steering one-hot / probabilities.

Training uses ground-truth parent answers (teacher forcing); evaluation uses the
model's own answers, as in the paper. With teacher forcing, every node's loss
depends only on ground truth context, so heads train independently on top of
the shared encoder.

Candidate objects are current-frame real boxes (`obj_valid & obj_frame == 0`).
Label masks are only used in the loss and to build teacher-forcing context,
never at inference.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smallgot.interface import (
    NUM_MOTION_CLASSES,
    NUM_SPEED_CLASSES,
    NUM_STEER_CLASSES,
    NUM_WAYPOINTS,
)
from smallgot.models.config import S3Config
from smallgot.models.direct_planner import l2_displacement, mlp_head
from smallgot.models.encoder import EncodedScene, SceneEncoder

T2 = NUM_WAYPOINTS * 2
M = NUM_MOTION_CLASSES
MAX_NOTABLE = 3.0  # answers list at most 3 objects; used to scale the count feature


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of `values` over True entries of `mask` (same shape); 0 if the mask is empty."""
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def pool_selected(tokens: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """Weighted mean of object tokens [B, N, D] by weight [B, N] -> ([B, D], count [B, 1])."""
    total = weight.sum(1, keepdim=True)
    pooled = (tokens * weight.unsqueeze(-1)).sum(1) / total.clamp(min=1e-6)
    return pooled, total / MAX_NOTABLE


def masked_max(tokens: Tensor, mask: Tensor) -> Tensor:
    """Max over selected objects [B, N, D] -> [B, D]; zeros where nothing is selected (or N = 0)."""
    if tokens.shape[1] == 0:
        return tokens.new_zeros(tokens.shape[0], tokens.shape[2])
    filled = tokens.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)
    return torch.where(mask.any(1, keepdim=True), filled, torch.zeros_like(filled))


def relative_traj(traj: Tensor, origin: Tensor, scale: float) -> Tensor:
    """Trajectory [..., T, 2] relative to origin [..., 2], scaled and flattened -> [..., 2T]."""
    return ((traj - origin.unsqueeze(-2)) * scale).flatten(-2)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmallGoT(nn.Module):
    def __init__(self, config: S3Config | None = None) -> None:
        super().__init__()
        self.config = cfg = config or S3Config()
        enc = cfg.encoder
        d, h, p = enc.d_model, cfg.head, enc.dropout
        self.pos_scale = enc.pos_scale
        self.encoder = SceneEncoder(enc)

        # Perception (Q1-Q4): one logit per object.
        self.q1_head = mlp_head(d, h, 1, p)
        self.q2_head = mlp_head(d, h, 1, p)
        self.q3_head = mlp_head(d + 1 + d + 1, h, 1, p)  # obj, own q2, pooled q2, count
        self.q4_head = None if cfg.q4_rule_merge else mlp_head(d + 2 + 2 * (d + 1), h, 1, p)

        # Prediction (Q5-Q7).
        self.q5_head = mlp_head(d + 1 + d + 1, h, T2 + M, p)  # obj, own q4, pooled q4, count
        self.q6_head = mlp_head(3 * d + 1, h, 1 + M + T2, p)  # cav, scene, pooled q4, count
        q7_in = d + 1 + T2 + M + 1 + M + T2 + 2  # obj, q5 answer, q6 answer, offset to CAV
        self.q7_head = None if cfg.q7_rule_merge else mlp_head(q7_in, h, T2 + M, p)

        # Planning (Q8-Q9).
        self.q8_embed = nn.Sequential(nn.Linear(T2 + M + 2, d), nn.GELU())  # per-object Q7 answer
        self.q8_head = mlp_head(3 * d + 1, h, NUM_SPEED_CLASSES + NUM_STEER_CLASSES, p)
        self.q9_head = mlp_head(d + NUM_SPEED_CLASSES + NUM_STEER_CLASSES, h, T2, p)

    # ------------------------------------------------------------------ forward

    def forward(self, batch: Mapping[str, Any], use_gt_context: bool | None = None) -> dict[str, Tensor]:
        """Run the graph. `use_gt_context` defaults to teacher forcing in train mode only."""
        if use_gt_context is None:
            use_gt_context = self.training and self.config.teacher_forcing
        gt = use_gt_context

        e = self.encoder(batch)
        cand = batch["obj_valid"] & (batch["obj_frame"] == 0)
        obj_xy = batch["obj_feats"][..., :2]
        out: dict[str, Tensor] = {"obj_candidate": cand}

        # Q1, Q2 (no parents).
        out["q1_logit"] = self._obj_logit(self.q1_head(e.obj_tokens), cand)
        out["q2_logit"] = self._obj_logit(self.q2_head(e.obj_tokens), cand)
        q1 = self._binary_ctx(batch, out, "q1", "q1_visible", cand, gt)
        q2 = self._binary_ctx(batch, out, "q2", "q2_occluding", cand, gt)

        # Q3 <- Q2.
        out["q3_logit"] = self._obj_logit(self.q3_head(self._obj_with(e, cand, q2)), cand)
        q3 = self._binary_ctx(batch, out, "q3", "q3_invisible", cand, gt)

        # Q4 <- Q1 + Q3.
        if self.q4_head is None:
            p4 = torch.maximum(torch.sigmoid(out["q1_logit"]), torch.sigmoid(out["q3_logit"]))
            out["q4_logit"] = torch.logit(p4.clamp(1e-6, 1 - 1e-6)).masked_fill(~cand, -1e4)
        else:
            x = self._obj_with(e, cand, q1, q3)
            out["q4_logit"] = self._obj_logit(self.q4_head(x), cand)
        q4 = self._binary_ctx(batch, out, "q4", "q4_notable", cand, gt)

        # Q5 <- Q4: per-object trajectory (offset from current position) + motion.
        y5 = self.q5_head(self._obj_with(e, cand, q4))
        out["q5_traj"] = self._obj_traj(y5[..., :T2], obj_xy)
        out["q5_motion_logits"] = y5[..., T2:]

        # Q6 <- Q4 + the other CAV's plan: is the CAV notable, its motion and trajectory.
        pooled4, count4 = pool_selected(e.obj_tokens, q4)
        y6 = self.q6_head(torch.cat([e.cav_token, e.scene, pooled4, count4], -1))
        out["q6_notable_logit"] = y6[:, 0]
        out["q6_motion_logits"] = y6[:, 1 : 1 + M]
        out["q6_traj"] = batch["cav_plan"] + y6[:, 1 + M :].view(-1, NUM_WAYPOINTS, 2) / self.pos_scale

        # Q7 <- Q5 + Q6.
        q5_ctx = self._q5_ctx(batch, out, q4, gt)
        q6_ctx = self._q6_ctx(batch, out, gt)
        if self.q7_head is None:
            out.update(self._q7_rule(batch, out, obj_xy))
        else:
            x = self._q7_input(e, batch, obj_xy, q5_ctx, q6_ctx)
            y7 = self.q7_head(x)
            out["q7_traj"] = self._obj_traj(y7[..., :T2], obj_xy)
            out["q7_motion_logits"] = y7[..., T2:]

        # Q8 <- Q7: pool the per-object predictions of the notable objects.
        q7_present, q7_traj, q7_motion = self._q7_ctx(batch, out, q4, gt)
        # Absolute (ego-frame) future positions matter for collision avoidance, so not relative.
        f = torch.cat([(q7_traj * self.pos_scale).flatten(-2), q7_motion, obj_xy * self.pos_scale], -1)
        f = self.q8_embed(f)
        mean7, count7 = pool_selected(f, q7_present)
        max7 = masked_max(f, q7_present > 0.5)
        y8 = self.q8_head(torch.cat([e.scene, mean7, max7, count7], -1))
        out["q8_speed_logits"] = y8[:, :NUM_SPEED_CLASSES]
        out["q8_steer_logits"] = y8[:, NUM_SPEED_CLASSES:]

        # Q9 <- Q8.
        speed, steer = self._q8_ctx(batch, out, gt)
        y9 = self.q9_head(torch.cat([e.scene, speed, steer], -1))
        out["q9_traj"] = y9.view(-1, NUM_WAYPOINTS, 2) / self.pos_scale
        return out

    # ------------------------------------------------------- forward helpers

    @staticmethod
    def _obj_logit(y: Tensor, cand: Tensor) -> Tensor:
        """[B, N, 1] -> [B, N]; non-candidate boxes get a very negative logit."""
        return y.squeeze(-1).masked_fill(~cand, -1e4)

    def _obj_traj(self, delta: Tensor, obj_xy: Tensor) -> Tensor:
        """Scaled per-object offsets [B, N, 2T] -> absolute waypoints [B, N, T, 2] in meters."""
        return obj_xy.unsqueeze(-2) + delta.unflatten(-1, (NUM_WAYPOINTS, 2)) / self.pos_scale

    def _obj_with(self, e: EncodedScene, cand: Tensor, *answers: Tensor) -> Tensor:
        """Object tokens + each parent's per-object answer + its pooled embedding and count."""
        parts = [e.obj_tokens]
        pooled = []
        for a in answers:
            a = a * cand
            parts.append(a.unsqueeze(-1))
            pa, ca = pool_selected(e.obj_tokens, a)
            pooled += [pa, ca]
        n = e.obj_tokens.shape[1]
        g = torch.cat(pooled, -1).unsqueeze(1).expand(-1, n, -1)
        return torch.cat(parts + [g], -1)

    def _hard(self) -> bool:
        return self.config.context_mode == "hard"

    def _binary_ctx(self, batch, out, node: str, label: str, cand: Tensor, gt: bool) -> Tensor:
        """Per-object 0/1 (or probability) answer of a perception node, zero off-candidate."""
        if gt:
            return batch[label] * cand
        p = torch.sigmoid(out[f"{node}_logit"])
        if self._hard():
            p = (p > self.config.obj_threshold).to(p.dtype)
        return p * cand

    def _class_ctx(self, logits: Tensor, num: int) -> Tensor:
        if self._hard():
            return F.one_hot(logits.argmax(-1), num).to(logits.dtype)
        return logits.softmax(-1)

    def _q5_ctx(self, batch, out, q4: Tensor, gt: bool) -> tuple[Tensor, Tensor, Tensor]:
        """(present [B, N], traj [B, N, T, 2], motion [B, N, M]) of the Q5 answer."""
        if gt:
            present = batch["q5_valid"].to(q4.dtype)
            motion = F.one_hot(batch["q5_motion"], M).to(q4.dtype)
            return present, batch["q5_traj"], motion * present.unsqueeze(-1)
        motion = self._class_ctx(out["q5_motion_logits"], M)
        return q4, out["q5_traj"], motion * q4.unsqueeze(-1)

    def _q6_ctx(self, batch, out, gt: bool) -> tuple[Tensor, Tensor, Tensor]:
        """(notable [B], motion [B, M], traj [B, T, 2]); zeros when there is no other CAV."""
        has_cav = batch["cav_valid"].to(out["q6_traj"].dtype)
        if gt:
            has = batch["q6_valid"].to(has_cav.dtype) * has_cav
            notable = batch["q6_notable"] * has
            motion = F.one_hot(batch["q6_motion"], M).to(has.dtype) * has.unsqueeze(-1)
            return notable, motion, batch["q6_traj"]
        p = torch.sigmoid(out["q6_notable_logit"])
        if self._hard():
            p = (p > self.config.obj_threshold).to(p.dtype)
        motion = self._class_ctx(out["q6_motion_logits"], M) * has_cav.unsqueeze(-1)
        return p * has_cav, motion, out["q6_traj"]

    def _q7_input(self, e, batch, obj_xy, q5_ctx, q6_ctx) -> Tensor:
        present5, traj5, motion5 = q5_ctx
        notable6, motion6, traj6 = q6_ctx
        n = obj_xy.shape[1]
        rel5 = relative_traj(traj5, obj_xy, self.pos_scale) * present5.unsqueeze(-1)
        rel6 = relative_traj(traj6.unsqueeze(1).expand(-1, n, -1, -1), obj_xy, self.pos_scale)
        rel6 = rel6 * notable6.view(-1, 1, 1)
        cav_xy = batch["cav_state"][:, None, :2]
        offset = (obj_xy - cav_xy) * self.pos_scale * batch["cav_valid"].view(-1, 1, 1)
        return torch.cat([
            e.obj_tokens, present5.unsqueeze(-1), rel5, motion5,
            notable6.view(-1, 1, 1).expand(-1, n, 1), motion6.unsqueeze(1).expand(-1, n, -1),
            rel6, offset,
        ], -1)

    def _q7_rule(self, batch, out, obj_xy) -> dict[str, Tensor]:
        """Fallback merge: copy Q5; the box at the other CAV takes Q6's answer if it is notable."""
        traj = out["q5_traj"].clone()
        motion = out["q5_motion_logits"].clone()
        if traj.shape[1] == 0:
            return {"q7_traj": traj, "q7_motion_logits": motion}
        dist = (obj_xy - batch["cav_state"][:, None, :2]).norm(dim=-1)
        dist = dist.masked_fill(~out["obj_candidate"], float("inf"))
        nearest = dist.argmin(1)
        use = (
            batch["cav_valid"]
            & (torch.sigmoid(out["q6_notable_logit"]) > self.config.obj_threshold)
            & (dist.gather(1, nearest[:, None]).squeeze(1) < self.config.cav_match_radius)
        )
        rows = torch.nonzero(use).squeeze(-1)
        traj[rows, nearest[rows]] = out["q6_traj"][rows]
        motion[rows, nearest[rows]] = out["q6_motion_logits"][rows]
        return {"q7_traj": traj, "q7_motion_logits": motion}

    def _q7_ctx(self, batch, out, q4: Tensor, gt: bool) -> tuple[Tensor, Tensor, Tensor]:
        """(present [B, N], traj [B, N, T, 2], motion [B, N, M]) of the Q7 answer."""
        if gt:
            present = batch["q7_valid"].to(q4.dtype)
            motion = F.one_hot(batch["q7_motion"], M).to(q4.dtype) * present.unsqueeze(-1)
            return present, batch["q7_traj"], motion
        motion = self._class_ctx(out["q7_motion_logits"], M) * q4.unsqueeze(-1)
        return q4, out["q7_traj"], motion

    def _q8_ctx(self, batch, out, gt: bool) -> tuple[Tensor, Tensor]:
        if gt:
            dtype = out["q8_speed_logits"].dtype
            return (F.one_hot(batch["q8_speed"], NUM_SPEED_CLASSES).to(dtype),
                    F.one_hot(batch["q8_steer"], NUM_STEER_CLASSES).to(dtype))
        return (self._class_ctx(out["q8_speed_logits"], NUM_SPEED_CLASSES),
                self._class_ctx(out["q8_steer_logits"], NUM_STEER_CLASSES))

    # --------------------------------------------------------------------- loss

    def compute_loss(self, out: Mapping[str, Tensor], batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Weighted sum of the nine node losses. Also returns each node loss and Q9 L2 (m)."""
        cand = out["obj_candidate"]
        lab = batch["obj_label_valid"] & cand
        losses: dict[str, Tensor] = {}

        def bce(logit: Tensor, target: Tensor, mask: Tensor) -> Tensor:
            raw = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
            return masked_mean(raw, mask)

        def ce(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
            raw = F.cross_entropy(logits.flatten(0, -2), target.flatten(), reduction="none")
            return masked_mean(raw, mask.flatten())

        def traj_l2(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
            return masked_mean(l2_displacement(pred, target).mean(-1), mask)

        losses["q1"] = bce(out["q1_logit"], batch["q1_visible"], lab)
        losses["q2"] = bce(out["q2_logit"], batch["q2_occluding"], lab)
        losses["q3"] = bce(out["q3_logit"], batch["q3_invisible"], lab)
        if self.q4_head is not None:
            losses["q4"] = bce(out["q4_logit"], batch["q4_notable"], lab)

        m5 = batch["q5_valid"] & cand
        losses["q5"] = traj_l2(out["q5_traj"], batch["q5_traj"], m5) + ce(
            out["q5_motion_logits"], batch["q5_motion"], m5)

        m6 = batch["q6_valid"] & batch["cav_valid"]
        losses["q6"] = (
            bce(out["q6_notable_logit"], batch["q6_notable"], m6)
            + ce(out["q6_motion_logits"], batch["q6_motion"], m6)
            + traj_l2(out["q6_traj"], batch["q6_traj"], m6)
        )

        if self.q7_head is not None:
            m7 = batch["q7_valid"] & cand
            losses["q7"] = traj_l2(out["q7_traj"], batch["q7_traj"], m7) + ce(
                out["q7_motion_logits"], batch["q7_motion"], m7)

        every = torch.ones_like(batch["q8_speed"], dtype=torch.bool)
        losses["q8"] = ce(out["q8_speed_logits"], batch["q8_speed"], every) + ce(
            out["q8_steer_logits"], batch["q8_steer"], every)

        q9_l2 = l2_displacement(out["q9_traj"], batch["q9_traj"]).mean()
        losses["q9"] = q9_l2

        w = self.config.loss_weights
        total = sum(w[k] * v for k, v in losses.items())
        result = {"loss": total, "q9_l2": q9_l2.detach()}
        result.update({f"loss_{k}": v.detach() for k, v in losses.items()})
        return result

    # ------------------------------------------------------------------ export

    def to_answers(self, out: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Model outputs -> label-format answers (same keys as the interface labels)."""
        th = self.config.obj_threshold
        cand = out["obj_candidate"]
        sel = lambda k: (torch.sigmoid(out[k]) > th) & cand  # noqa: E731
        return {
            "q1_visible": sel("q1_logit").float(),
            "q2_occluding": sel("q2_logit").float(),
            "q3_invisible": sel("q3_logit").float(),
            "q4_notable": sel("q4_logit").float(),
            "q5_traj": out["q5_traj"],
            "q5_motion": out["q5_motion_logits"].argmax(-1),
            "q6_notable": (torch.sigmoid(out["q6_notable_logit"]) > th).float(),
            "q6_motion": out["q6_motion_logits"].argmax(-1),
            "q6_traj": out["q6_traj"],
            "q7_traj": out["q7_traj"],
            "q7_motion": out["q7_motion_logits"].argmax(-1),
            "q8_speed": out["q8_speed_logits"].argmax(-1),
            "q8_steer": out["q8_steer_logits"].argmax(-1),
            "q9_traj": out["q9_traj"],
        }
