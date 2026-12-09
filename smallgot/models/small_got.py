"""S3: Small-GoT.

The shared scene encoder (identical to S1) followed by nine heads wired as the V2V-GoT
graph of thoughts (paper Fig. 4a; docs/data_interface.md section 5):

    Q1 <- F + own_plan                 Q2 <- F
    Q3 <- F + own_plan + Q2            Q4 <- F + own_plan + Q1 + Q3
    Q5 <- F + own_plan + Q4            Q6 <- F + Q4 + other CAV plan
    Q7 <- F + own_plan + Q5 + Q6       Q8 <- F + own_plan + Q7
    Q9 <- F + Q8                       (never sees own_plan)

``own_plan`` reaches exactly the heads whose question text contains it in the paper's data
(``OWN_PLAN_HEADS``). It is never an encoder input, and Q2, Q6 and Q9 never read it.
Likewise the other CAV's shared plan reaches only Q6 (``OTHER_CAV_PLAN_HEADS``), as in the
paper, where only the Q6 question contains it; Q7 sees it through Q6's answer. (Legacy runs
with ``EncoderConfig.other_cav_plan_input`` had it in F instead.)

Heads pass only *discrete answers* to their children (data_interface rule 2):

* Q1-Q4: one 0/1 flag per current-frame detection. A child also gets the mean of the shared
  detection tokens over the flagged detections (a function of F and the flags only) and
  whether anything is flagged.
* Q5 / Q7: per flagged detection, motion one-hot + 3 s position.
* Q6: notable flag + motion one-hot + 3 s position of the other CAV.
* Q8: speed one-hot + steering one-hot.

Training passes the ground-truth answers (teacher forcing, as in the paper); evaluation passes
the model's own answers. As in the paper, where a child's question contains the parent's answer
sentence (at most 3 distinct objects, both in training and at test time), the default
``context_mode="objects"`` flags one detection per answer object: in training the detection
nearest each ground-truth object (within 2 m), at test time the de-duplicated top-3 selection
that is also exported as the answer. ``context_mode="detections"`` (ablation) instead flags
every detection within 2 m of an answer object in training (the per-detection labels, which
include duplicates from the two CAVs) and every detection above ``obj_threshold`` at test time.
The per-detection classifiers are trained on the per-detection labels in both modes.

All positions are in the ModelBatch frame (the asker frame by default), in metres.

Supplementary switches (off in the main runs; see ``S3Config``): ``q9_cv_residual`` adds Q9's
output to the asker's constant-velocity extrapolation, and ``own_plan_source="constant_velocity"``
replaces own_plan with that extrapolation (no future information) for every head that reads it.

``S3Config.graph`` picks the reasoning graph that ``forward`` runs:

* ``"full"`` (S3, Fig. 4a): the graph above.
* ``"simplified_prediction"`` (S5, Fig. 4c): Q6 and Q7 are skipped and Q8 reads Q5's answer in
  place of Q7's (same encoding: Q5 and Q7 both describe the Q4 objects). As in the paper this is
  a test-time change on the S3 weights; the modules are the same, so S3 checkpoints load as is.
* ``"simplified_perception"`` (S4, Fig. 4b): a separately trained model. As in the paper (Sec.
  V-C-1), it is trained on the whole training set (all nine nodes, as S3) plus one extra Q4
  sample per training sample asked *without context*: here the same Q4 head is run a second time
  with the Q1 / Q3 context empty (no flags, nothing pooled; own_plan stays, as it is part of the
  Q4 question) and scored against the same Q4 label (loss ``q4_no_context``). In eval mode the
  graph is Fig. 4b: Q1-Q3 are skipped and Q4 answers without context; Q5-Q9 are as in S3.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from smallgot.models.adapter import ModelBatch
from smallgot.models.answers import s3_answers, select_objects
from smallgot.models.config import GRAPHS, Q4_NO_CONTEXT, S3Config
from smallgot.models.constants import CURRENT, MATCH_DIST, NUM_MOTION, NUM_SPEED, NUM_STEER, NUM_WAYPOINTS
from smallgot.models.direct_planner import constant_velocity_plan, l2_displacement, mlp_head
from smallgot.models.encoder import EncodedScene, SceneEncoder

M = NUM_MOTION
ANSWER_DIM = 1 + M + 2  # flag, motion one-hot, 3 s position (relative to the detection)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of `values` over True entries of `mask` (same shape); 0 if the mask is empty."""
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def pool_flagged(tokens: Tensor, flags: Tensor) -> Tensor:
    """Mean of tokens [B, N, D] over flagged detections + an 'any flagged' bit -> [B, D + 1]."""
    total = flags.sum(1, keepdim=True)
    pooled = (tokens * flags.unsqueeze(-1)).sum(1) / total.clamp(min=1.0)
    return torch.cat([pooled, (total > 0).to(tokens.dtype)], -1)


def masked_max(tokens: Tensor, mask: Tensor) -> Tensor:
    """Max over masked rows [B, N, D] -> [B, D]; zeros where nothing is selected."""
    filled = tokens.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)
    return torch.where(mask.any(1, keepdim=True), filled, torch.zeros_like(filled))


def motion_one_hot(motion: Tensor) -> Tensor:
    """Class indices (-1 = none) -> one-hot float, all zeros for -1."""
    return F.one_hot(motion.clamp(min=0), M).float() * (motion >= 0).unsqueeze(-1).float()


def nearest_detection_per_object(
    obj_pos: Tensor, obj_valid: Tensor, det_xy: Tensor, det_valid: Tensor, max_dist: float = MATCH_DIST
) -> tuple[Tensor, Tensor]:
    """Flag the detection nearest each answer object (if within max_dist).

    Args:
        obj_pos [B, K, 2], obj_valid [B, K]: answer objects; det_xy [B, N, 2], det_valid [B, N].
    Returns:
        flags [B, N] float, and obj_of_det [B, N] long (answer-object index per flagged detection,
        -1 elsewhere). Objects without a detection within max_dist flag nothing.
    """
    d = torch.cdist(obj_pos, det_xy).masked_fill(~det_valid.unsqueeze(1), float("inf"))  # [B, K, N]
    dist, nearest = d.min(-1)  # [B, K]
    ok = obj_valid & (dist < max_dist)
    obj_of_det = torch.full(det_valid.shape, -1, dtype=torch.long, device=det_xy.device)
    rows = torch.arange(det_xy.shape[0], device=det_xy.device)
    for k in range(obj_pos.shape[1]):
        r = rows[ok[:, k]]
        obj_of_det[r, nearest[r, k]] = k
    return (obj_of_det >= 0).float(), obj_of_det


def selection_flags(prob: Tensor, det_xy: Tensor, valid: Tensor, threshold: float) -> Tensor:
    """0/1 per detection for the de-duplicated top-3 selection (the exported answer)."""
    index, selected = select_objects(prob, det_xy, valid, threshold)
    flags = torch.zeros_like(prob)
    return flags.scatter_add(1, index, selected.to(prob.dtype)).clamp(max=1.0)


def bce(logit: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    raw = F.binary_cross_entropy_with_logits(logit, target.float(), reduction="none")
    return masked_mean(raw, mask)


def ce(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    raw = F.cross_entropy(logits.flatten(0, -2), target.clamp(min=0).flatten(), reduction="none")
    return masked_mean(raw, mask.flatten())


def point_l2(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return masked_mean(l2_displacement(pred, target), mask)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmallGoT(nn.Module):
    def __init__(self, config: S3Config | None = None) -> None:
        super().__init__()
        self.config = cfg = config or S3Config()
        if cfg.context_mode not in ("objects", "detections"):
            raise ValueError(f"unknown context_mode {cfg.context_mode!r}")
        if cfg.graph not in GRAPHS:
            raise ValueError(f"unknown graph {cfg.graph!r} (expected one of {GRAPHS})")
        if cfg.own_plan_source not in ("true", "constant_velocity"):
            raise ValueError(f"unknown own_plan_source {cfg.own_plan_source!r}")
        if cfg.graph == "simplified_perception" and cfg.q4_rule_merge:
            raise ValueError("the simplified perception graph needs the Q4 head (q4_rule_merge=False)")
        enc = cfg.encoder
        d, h, p = enc.d_model, cfg.head, enc.dropout
        self.pos_scale = enc.pos_scale
        self.encoder = SceneEncoder(enc)
        # own_plan embedding, read only by OWN_PLAN_HEADS (q1, q3, q4, q5, q7, q8).
        self.plan_embed = nn.Sequential(nn.Linear(NUM_WAYPOINTS * 2, d), nn.GELU())
        ctx = d + 1  # pooled parent selection + any-flag

        # Perception (Q1-Q4): one logit per current-frame detection.
        self.q1_head = mlp_head(2 * d, h, 1, p)  # det, plan
        self.q2_head = mlp_head(d, h, 1, p)  # det
        self.q3_head = mlp_head(2 * d + 1 + ctx, h, 1, p)  # det, plan, q2 flag, q2 pooled
        self.q4_head = None if cfg.q4_rule_merge else mlp_head(2 * d + 2 * (1 + ctx), h, 1, p)

        # Prediction (Q5-Q7): motion logits + 3 s position offset.
        self.q5_head = mlp_head(2 * d + 1 + ctx, h, M + 2, p)  # det, plan, q4 flag, q4 pooled
        # The other CAV's plan, read only by Q6 (absent in legacy runs, where it is in F).
        self.legacy_cav_plan = enc.other_cav_plan_input
        self.cav_plan_embed = (None if self.legacy_cav_plan
                               else nn.Sequential(nn.Linear(NUM_WAYPOINTS * 2, d), nn.GELU()))
        q6_in = 2 * d + ctx + (0 if self.legacy_cav_plan else d)
        self.q6_head = mlp_head(q6_in, h, 1 + M + 2, p)  # cav, scene, q4 pooled (, cav plan)
        q7_in = 2 * d + ANSWER_DIM + ANSWER_DIM + 2  # det, plan, q5 answer, q6 answer, offset to CAV
        self.q7_head = None if cfg.q7_rule_merge else mlp_head(q7_in, h, M + 2, p)

        # Planning (Q8-Q9).
        self.q8_embed = nn.Sequential(nn.Linear(M + 4, d), nn.GELU())  # Q7 answer: motion, 3 s pos, pos
        # Q8's own view of own_plan (same input as plan_embed, separate weights; see S3Config).
        self.q8_plan_embed = (nn.Sequential(nn.Linear(NUM_WAYPOINTS * 2, d), nn.GELU())
                              if cfg.q8_own_plan_embed else None)
        self.q8_head = mlp_head(3 * d + d + 1, h, NUM_SPEED + NUM_STEER, p)  # scene, plan, mean, max, any
        self.q9_head = mlp_head(d + NUM_SPEED + NUM_STEER, h, NUM_WAYPOINTS * 2, p)

    # ------------------------------------------------------------------ forward

    def forward(self, batch: ModelBatch, use_gt_context: bool | None = None) -> dict[str, Tensor]:
        """Run the graph. `use_gt_context` defaults to teacher forcing in train mode only."""
        if use_gt_context is None:
            use_gt_context = self.training and self.config.teacher_forcing
        lab = batch.labels if use_gt_context else None
        if use_gt_context and lab is None:
            raise ValueError("teacher forcing needs labels")

        e = self.encoder.encode(batch)
        valid = e.det_valid
        det_xy = batch.encoder["det_boxes"][:, CURRENT, :, :2]
        tok = e.det_tokens
        n = tok.shape[1]
        cv_plan = constant_velocity_plan(batch.encoder)
        own_plan = cv_plan if self.config.own_plan_source == "constant_velocity" else batch.head_only["own_plan"]
        plan = self.plan_embed(own_plan.flatten(1) * self.pos_scale)  # OWN_PLAN_HEADS only
        plan_n = plan.unsqueeze(1).expand(-1, n, -1)
        per_det = lambda *xs: torch.cat([x if x.dim() == 3 else x.unsqueeze(1).expand(-1, n, -1)  # noqa: E731
                                         for x in xs], -1)
        out: dict[str, Tensor] = {"det_valid": valid, "det_xy": det_xy}
        q4_with_context = lambda q1, q3: self._logit(self.q4_head(per_det(  # noqa: E731
            tok, plan_n, q1.unsqueeze(-1), pool_flagged(tok, q1), q3.unsqueeze(-1), pool_flagged(tok, q3))), valid)
        no_context = torch.zeros_like(valid, dtype=tok.dtype)  # no flagged object

        # S4 (simplified perception) runs the full perception graph in training only (module docstring).
        if self.config.graph == "simplified_perception" and not self.training:
            # Fig. 4b: Q1-Q3 are skipped; Q4 <- plan only (empty Q1 / Q3 context).
            out["q4_logit"] = q4_with_context(no_context, no_context)
        else:
            # Q1 <- plan;  Q2 <- (nothing).
            out["q1_logit"] = self._logit(self.q1_head(per_det(tok, plan_n)), valid)
            out["q2_logit"] = self._logit(self.q2_head(tok), valid)
            q1 = self._flags(lab, out, "q1", valid, det_xy)
            q2 = self._flags(lab, out, "q2", valid, det_xy)

            # Q3 <- plan + Q2.
            out["q3_logit"] = self._logit(
                self.q3_head(per_det(tok, plan_n, q2.unsqueeze(-1), pool_flagged(tok, q2))), valid)
            q3 = self._flags(lab, out, "q3", valid, det_xy)

            # Q4 <- plan + Q1 + Q3 (or the rule Q4 = Q1 OR Q3, exact on the labels).
            if self.q4_head is None:
                p4 = torch.maximum(torch.sigmoid(out["q1_logit"]), torch.sigmoid(out["q3_logit"]))
                out["q4_logit"] = torch.logit(p4.clamp(1e-6, 1 - 1e-6)).masked_fill(~valid, -1e4)
            else:
                out["q4_logit"] = q4_with_context(q1, q3)
            out.update({"ctx_q1": q1, "ctx_q2": q2, "ctx_q3": q3})  # context passed downstream
            if self.config.graph == "simplified_perception":
                # S4 training: the extra Q4 sample without context (same head, same label).
                out[f"{Q4_NO_CONTEXT}_logit"] = q4_with_context(no_context, no_context)
        q4 = self._flags(lab, out, "q4", valid, det_xy)
        pooled4 = pool_flagged(tok, q4)
        out["ctx_q4"] = q4

        # Q5 <- plan + Q4: motion and 3 s position of each detection.
        y5 = self.q5_head(per_det(tok, plan_n, q4.unsqueeze(-1), pooled4))
        out["q5_motion_logits"], out["q5_future"] = y5[..., :M], self._offset(det_xy, y5[..., M:])

        q5_ans = self._object_answer(lab, out, "q5", q4, det_xy)
        if self.config.graph == "simplified_prediction":
            # Fig. 4c: no Q6 / Q7; Q8 reads Q5's answer.
            pred_ans = q5_ans
        else:
            # Q6 <- Q4 (+ the other CAV's plan, inside F): is the other CAV notable, motion, 3 s position.
            cav_plan = batch.head_only["other_cav_plan"]
            q6_in = [e.cav_token, e.scene, pooled4]
            if not self.legacy_cav_plan:
                q6_in.append(self.cav_plan_embed(cav_plan.flatten(1) * self.pos_scale) * e.cav_valid.unsqueeze(-1))
            y6 = self.q6_head(torch.cat(q6_in, -1))
            plan_end = cav_plan[:, -1]
            out["q6_notable_logit"] = y6[:, 0]
            out["q6_motion_logits"] = y6[:, 1:1 + M]
            out["q6_future"] = self._offset(plan_end, y6[:, 1 + M:])

            # Q7 <- plan + Q5 + Q6.
            q6_ans = self._q6_answer(lab, out, e, det_xy)
            if self.q7_head is None:
                out.update(self._q7_rule(out, e, det_xy, batch.encoder["other_cav_state"][:, CURRENT, :2]))
            else:
                cav_xy = batch.encoder["other_cav_state"][:, CURRENT, :2]
                offset = (det_xy - cav_xy.unsqueeze(1)) * self.pos_scale * e.cav_valid.view(-1, 1, 1)
                y7 = self.q7_head(per_det(tok, plan_n, q5_ans, q6_ans, offset))
                out["q7_motion_logits"], out["q7_future"] = y7[..., :M], self._offset(det_xy, y7[..., M:])
            pred_ans = self._object_answer(lab, out, "q7", q4, det_xy)

        # Q8 <- plan + Q7 (Q5 in the simplified prediction graph): pool the answers of the flagged objects.
        flag7 = pred_ans[..., 0] > 0.5
        f = self.q8_embed(torch.cat([pred_ans[..., 1:], det_xy * self.pos_scale], -1))
        mean7 = pool_flagged(f, flag7.float())
        plan8 = (plan if self.q8_plan_embed is None
                 else self.q8_plan_embed(own_plan.flatten(1) * self.pos_scale))
        y8 = self.q8_head(torch.cat([e.scene, plan8, masked_max(f, flag7), mean7], -1))
        out["q8_speed_logits"], out["q8_steer_logits"] = y8[:, :NUM_SPEED], y8[:, NUM_SPEED:]

        # Q9 <- Q8 only (no own_plan).
        speed, steer = self._q8_answer(lab, out)
        y9 = self.q9_head(torch.cat([e.scene, speed, steer], -1))
        out["q9_traj"] = y9.view(-1, NUM_WAYPOINTS, 2) / self.pos_scale
        if self.config.q9_cv_residual:
            out["q9_traj"] = out["q9_traj"] + cv_plan
        return out

    # ------------------------------------------------------- forward helpers

    @staticmethod
    def _logit(y: Tensor, valid: Tensor) -> Tensor:
        """[B, N, 1] -> [B, N]; padded detections get a very negative logit."""
        return y.squeeze(-1).masked_fill(~valid, -1e4)

    def _offset(self, origin: Tensor, delta: Tensor) -> Tensor:
        """Scaled offsets -> absolute positions in metres."""
        return origin + delta / self.pos_scale

    @property
    def _per_object(self) -> bool:
        return self.config.context_mode == "objects"

    def _flags(self, lab, out, node: str, valid: Tensor, det_xy: Tensor) -> Tensor:
        """0/1 per detection: the ground-truth answer (teacher forcing) or the model's answer."""
        if lab is not None:
            if self._per_object:
                return nearest_detection_per_object(lab[node]["pos"], lab[node]["valid"], det_xy, valid)[0]
            return ((lab[f"det_{node}"] > 0) & valid).float()
        prob = torch.sigmoid(out[f"{node}_logit"])
        if self._per_object:
            return selection_flags(prob, det_xy, valid, self.config.obj_threshold)
        return ((prob > self.config.obj_threshold) & valid).float()

    def _object_answer(self, lab, out, node: str, q4: Tensor, det_xy: Tensor) -> Tensor:
        """Q5 / Q7 answer per detection: [flag, motion one-hot, 3 s position - detection position]."""
        if lab is not None and self._per_object:
            flag, obj = nearest_detection_per_object(lab[node]["pos"], lab[node]["valid"], det_xy, out["det_valid"])
            idx = obj.clamp(min=0)
            motion = torch.gather(lab[node]["motion"], 1, idx).masked_fill(obj < 0, -1)
            motion = motion_one_hot(motion)
            future = torch.gather(lab[node]["future_3s"], 1, idx.unsqueeze(-1).expand(-1, -1, 2))
        elif lab is not None:
            flag = (lab[f"det_{node}"] > 0).float()
            motion = motion_one_hot(lab[f"det_{node}_motion"])
            future = lab[f"det_{node}_future_3s"]
        else:
            flag = q4  # Q5 and Q7 describe the Q4 objects
            motion = F.one_hot(out[f"{node}_motion_logits"].argmax(-1), M).float()
            future = out[f"{node}_future"]
        rel = (future - det_xy) * self.pos_scale
        return torch.cat([flag.unsqueeze(-1), motion, rel], -1) * flag.unsqueeze(-1)

    def _q6_answer(self, lab, out, e: EncodedScene, det_xy: Tensor) -> Tensor:
        """Q6 answer broadcast to detections: [notable, motion one-hot, 3 s position - detection]."""
        if lab is not None:
            notable = lab["q6"]["notable"].float()
            motion = motion_one_hot(lab["q6"]["motion"])
            future = lab["q6"]["future_3s"]
        else:
            notable = (torch.sigmoid(out["q6_notable_logit"]) > self.config.obj_threshold).float()
            motion = F.one_hot(out["q6_motion_logits"].argmax(-1), M).float()
            future = out["q6_future"]
        has = e.cav_valid.float()
        n = det_xy.shape[1]
        rel = (future.unsqueeze(1) - det_xy) * self.pos_scale
        ans = torch.cat([notable.view(-1, 1, 1).expand(-1, n, 1), motion.unsqueeze(1).expand(-1, n, -1), rel], -1)
        return ans * has.view(-1, 1, 1)

    def _q7_rule(self, out, e: EncodedScene, det_xy: Tensor, cav_xy: Tensor) -> dict[str, Tensor]:
        """Fallback merge: copy Q5; the detection nearest the other CAV takes Q6's answer if notable."""
        future = out["q5_future"].clone()
        motion = out["q5_motion_logits"].clone()
        dist = (det_xy - cav_xy.unsqueeze(1)).norm(dim=-1).masked_fill(~e.det_valid, float("inf"))
        nearest = dist.argmin(1)
        use = (e.cav_valid
               & (torch.sigmoid(out["q6_notable_logit"]) > self.config.obj_threshold)
               & (dist.gather(1, nearest[:, None]).squeeze(1) < self.config.cav_match_radius))
        rows = torch.nonzero(use).squeeze(-1)
        future[rows, nearest[rows]] = out["q6_future"][rows]
        motion[rows, nearest[rows]] = out["q6_motion_logits"][rows]
        return {"q7_future": future, "q7_motion_logits": motion}

    @staticmethod
    def _q8_answer(lab, out) -> tuple[Tensor, Tensor]:
        if lab is not None:
            return (F.one_hot(lab["q8"]["speed"], NUM_SPEED).float(),
                    F.one_hot(lab["q8"]["steer"], NUM_STEER).float())
        return (F.one_hot(out["q8_speed_logits"].argmax(-1), NUM_SPEED).float(),
                F.one_hot(out["q8_steer_logits"].argmax(-1), NUM_STEER).float())

    def to_answers(self, out: Mapping[str, Tensor], batch: ModelBatch) -> dict:
        """Label-format answers of all nine nodes in the ego(t) frame (see answers.py)."""
        return s3_answers(out, batch, self.config.obj_threshold)

    # --------------------------------------------------------------------- loss

    def compute_loss(self, out: Mapping[str, Tensor], batch: ModelBatch) -> dict[str, Tensor]:
        """Weighted sum of the node losses. Also returns each node loss and Q9 L2 (m).

        Nodes the graph skipped (Q6 and Q7 in the simplified prediction graph, Q1-Q3 in the
        simplified perception graph at test time) have no loss. S4 in training adds the
        ``q4_no_context`` loss: the Q4 label, for the Q4 head run without context.
        """
        lab = batch.labels
        valid = out["det_valid"]
        losses: dict[str, Tensor] = {}

        for q in ("q1", "q2", "q3"):
            if f"{q}_logit" in out:
                losses[q] = bce(out[f"{q}_logit"], lab[f"det_{q}"], valid)
        if self.q4_head is not None:
            losses["q4"] = bce(out["q4_logit"], lab["det_q4"], valid)
        if f"{Q4_NO_CONTEXT}_logit" in out:
            losses[Q4_NO_CONTEXT] = bce(out[f"{Q4_NO_CONTEXT}_logit"], lab["det_q4"], valid)

        for q in ("q5",) + (("q7",) if "q7_future" in out and self.q7_head is not None else ()):
            pos = (lab[f"det_{q}"] > 0) & valid
            losses[q] = (ce(out[f"{q}_motion_logits"], lab[f"det_{q}_motion"], pos & (lab[f"det_{q}_motion"] >= 0))
                         + point_l2(out[f"{q}_future"], lab[f"det_{q}_future_3s"], pos))

        if "q6_notable_logit" in out:
            has = batch.encoder["other_cav_valid"]
            losses["q6"] = (bce(out["q6_notable_logit"], lab["q6"]["notable"], has)
                            + ce(out["q6_motion_logits"], lab["q6"]["motion"], has & (lab["q6"]["motion"] >= 0))
                            + point_l2(out["q6_future"], lab["q6"]["future_3s"], has))

        every = torch.ones_like(lab["q8"]["speed"], dtype=torch.bool)
        losses["q8"] = (ce(out["q8_speed_logits"], lab["q8"]["speed"], every)
                        + ce(out["q8_steer_logits"], lab["q8"]["steer"], every))

        q9_l2 = l2_displacement(out["q9_traj"], lab["q9"]["traj"]).mean()
        losses["q9"] = q9_l2

        w = {Q4_NO_CONTEXT: self.config.loss_weights["q4"], **self.config.loss_weights}
        total = sum(w[k] * v for k, v in losses.items())
        result = {"loss": total, "q9_l2": q9_l2.detach()}
        result.update({f"loss_{k}": v.detach() for k, v in losses.items()})
        return result
