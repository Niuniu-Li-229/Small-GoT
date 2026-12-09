"""Model outputs -> answers in the label format of ``smallgot.data.qa_parser``.

The answers have exactly the structure of ``batch["labels"]`` (minus the per-detection
``det_*`` entries), with a leading batch dimension, and all positions are mapped back to the
ego(t) frame, so evaluation code can treat answers and labels the same way:

    q1..q4: {"pos": [B, 3, 2], "valid": [B, 3]}
            (q1..q3 are absent when the graph skips them: S4, simplified perception)
    q5, q7: {"pos", "valid", "motion": [B, 3] (-1 = none), "future_3s": [B, 3, 2]}
    q6:     {"notable": [B], "motion": [B], "pos": [B, 2], "future_3s": [B, 2]}
            (q6 and q7 are absent when the graph skips them: S5, simplified prediction)
    q8:     {"speed": [B], "steer": [B]}
    q9:     {"traj": [B, 6, 2]}

Object answers list at most ``MAX_OBJ`` detections: detections are taken by decreasing
probability, skipping any within ``MATCH_DIST`` of one already taken (both CAVs often detect
the same object), and only above the threshold. Positions are detection centres; turning
them into answer sentences (one decimal) is the evaluation converter's job.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor

from smallgot.models.adapter import ModelBatch
from smallgot.models.constants import CURRENT, MATCH_DIST, MAX_OBJ


def select_objects(
    prob: Tensor,
    xy: Tensor,
    valid: Tensor,
    threshold: float,
    max_obj: int = MAX_OBJ,
    min_dist: float = MATCH_DIST,
) -> tuple[Tensor, Tensor]:
    """Greedy de-duplicated top-k selection.

    Args:
        prob: [B, N] probabilities; xy: [B, N, 2] positions; valid: [B, N] real detections.
    Returns:
        index [B, max_obj] (long) and selected [B, max_obj] (bool); unselected slots point at 0.
    """
    b = prob.shape[0]
    score = prob.masked_fill(~valid, -1.0)
    index = torch.zeros(b, max_obj, dtype=torch.long, device=prob.device)
    selected = torch.zeros(b, max_obj, dtype=torch.bool, device=prob.device)
    rows = torch.arange(b, device=prob.device)
    for k in range(max_obj):
        best_score, best = score.max(1)
        ok = best_score > threshold
        index[:, k] = torch.where(ok, best, torch.zeros_like(best))
        selected[:, k] = ok
        near = (xy - xy[rows, best].unsqueeze(1)).norm(dim=-1) < min_dist
        score = score.masked_fill(near & ok.unsqueeze(1), -1.0)
    return index, selected


def _gather(x: Tensor, index: Tensor) -> Tensor:
    """x [B, N, ...] at index [B, K] -> [B, K, ...]."""
    shape = index.shape + (1,) * (x.dim() - 2)
    return torch.gather(x, 1, index.view(shape).expand(index.shape + x.shape[2:]))


def _objects(frame, prob, det_xy, valid, threshold) -> tuple[dict[str, Tensor], Tensor]:
    index, sel = select_objects(prob, det_xy, valid, threshold)
    pos = frame.points_to_ego(_gather(det_xy, index)) * sel.unsqueeze(-1)
    return {"pos": pos, "valid": sel}, index


def _predictions(frame, objects, index, motion_logits, future) -> dict[str, Tensor]:
    sel = objects["valid"]
    motion = torch.where(sel, _gather(motion_logits, index).argmax(-1), torch.full_like(index, -1))
    fut = frame.points_to_ego(_gather(future, index)) * sel.unsqueeze(-1)
    return {**objects, "motion": motion, "future_3s": fut}


@torch.no_grad()
def s3_answers(out: Mapping[str, Tensor], batch: ModelBatch, threshold: float = 0.5) -> dict:
    """Answers of all nine nodes from SmallGoT outputs (run the model in eval mode)."""
    frame, valid, det_xy = batch.frame, out["det_valid"], out["det_xy"]
    answers = {}
    # Nodes the graph skipped (Q1-Q3 in S4, simplified perception) are left out.
    for q in ("q1", "q2", "q3"):
        if f"{q}_logit" in out:
            answers[q], _ = _objects(frame, torch.sigmoid(out[f"{q}_logit"]), det_xy, valid, threshold)
    answers["q4"], q4_index = _objects(frame, torch.sigmoid(out["q4_logit"]), det_xy, valid, threshold)
    # Q5 and Q7 describe the Q4 objects. Nodes the graph skipped (Q6, Q7 in S5) are left out.
    for q in ("q5", "q7"):
        if f"{q}_future" in out:
            answers[q] = _predictions(frame, answers["q4"], q4_index, out[f"{q}_motion_logits"], out[f"{q}_future"])
    has = batch.encoder["other_cav_valid"]  # False only without another CAV (S2)
    if "q6_notable_logit" in out:
        answers["q6"] = {
            "notable": ((torch.sigmoid(out["q6_notable_logit"]) > threshold) & has).long(),
            "motion": torch.where(has, out["q6_motion_logits"].argmax(-1), -1),
            "pos": frame.points_to_ego(batch.encoder["other_cav_state"][:, CURRENT, :2]) * has.unsqueeze(-1),
            "future_3s": frame.points_to_ego(out["q6_future"]) * has.unsqueeze(-1),
        }
    answers["q8"] = {"speed": out["q8_speed_logits"].argmax(-1), "steer": out["q8_steer_logits"].argmax(-1)}
    answers["q9"] = {"traj": frame.points_to_ego(out["q9_traj"])}
    return answers
