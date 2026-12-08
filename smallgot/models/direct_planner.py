"""S1: direct planner (= the V2V-LLM baseline without GoT).

Same encoder and encoder inputs as Small-GoT (S3), followed by a single trajectory head.
Trained only with the Q9 label; no intermediate (Q1-Q8) supervision, no ``own_plan`` and no
other-CAV plan (as V2V-LLM's planning question).
This is the "fusion, no GoT" side of the core S1 vs S3 comparison (C2, H1).

Inputs and outputs are in the ``ModelBatch`` frame (the asker frame by default).

``S1Config.q9_cv_residual`` (supplementary experiment, off in the main runs): the head outputs a
correction added to the constant-velocity extrapolation of the asker (the S0 baseline), computed
from the asker's t-1 and t positions, which are already encoder inputs.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from smallgot.models.adapter import ModelBatch
from smallgot.models.config import HeadConfig, S1Config
from smallgot.models.constants import CURRENT, FRAMES_PER_WAYPOINT, NUM_WAYPOINTS
from smallgot.models.encoder import SceneEncoder


def constant_velocity_plan(encoder_inputs: Mapping[str, Tensor]) -> Tensor:
    """The asker's 6 waypoints if it keeps its t-1 -> t displacement (S0) -> [B, T, 2], metres.

    Uses only ``asker_state`` and ``has_prev`` (encoder inputs) and works in any frame, since
    p(t) + k (p(t) - p(t-1)) commutes with rigid transforms. Without a t-1 frame it stays put.
    """
    state = encoder_inputs["asker_state"][..., :2]  # [B, 2, 2]: t-1, t
    step = (state[:, CURRENT] - state[:, 0]) * encoder_inputs["has_prev"].to(state.dtype).unsqueeze(-1)
    k = torch.arange(1, NUM_WAYPOINTS + 1, dtype=state.dtype, device=state.device) * FRAMES_PER_WAYPOINT
    return state[:, CURRENT].unsqueeze(1) + k.view(1, -1, 1) * step.unsqueeze(1)


def l2_displacement(pred: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    """Per-waypoint Euclidean distance [..., T]. eps keeps the gradient finite at 0."""
    return torch.sqrt(((pred - target) ** 2).sum(-1) + eps)


def mlp_head(d_in: int, cfg: HeadConfig, d_out: int, dropout: float = 0.0) -> nn.Sequential:
    """`cfg.num_layers` hidden layers of width `cfg.hidden` (GELU + dropout), then a linear output."""
    layers: list[nn.Module] = []
    width = d_in
    for _ in range(cfg.num_layers):
        layers += [nn.Linear(width, cfg.hidden), nn.GELU(), nn.Dropout(dropout)]
        width = cfg.hidden
    layers.append(nn.Linear(width, d_out))
    return nn.Sequential(*layers)


class TrajectoryHead(nn.Module):
    """Maps a vector [B, D] to T waypoints [B, T, 2] in metres."""

    def __init__(self, d_in: int, cfg: HeadConfig, pos_scale: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = mlp_head(d_in, cfg, NUM_WAYPOINTS * 2, dropout)
        self.pos_scale = pos_scale

    def forward(self, x: Tensor) -> Tensor:
        # The network works in scaled units; convert back to metres.
        return self.net(x).view(-1, NUM_WAYPOINTS, 2) / self.pos_scale


class DirectPlanner(nn.Module):
    def __init__(self, config: S1Config | None = None) -> None:
        super().__init__()
        self.config = config or S1Config()
        enc = self.config.encoder
        self.encoder = SceneEncoder(enc)
        self.q9_head = TrajectoryHead(enc.d_model, self.config.q9_head, enc.pos_scale, enc.dropout)

    def forward(self, batch: ModelBatch) -> dict[str, Tensor]:
        scene = self.encoder.encode(batch).scene
        traj = self.q9_head(scene)
        if self.config.q9_cv_residual:
            traj = traj + constant_velocity_plan(batch.encoder)
        return {"q9_traj": traj}

    def to_answers(self, outputs: Mapping[str, Tensor], batch: ModelBatch) -> dict:
        """Q9 answer in the ego(t) frame (see answers.py)."""
        return {"q9": {"traj": batch.frame.points_to_ego(outputs["q9_traj"]).detach()}}

    def compute_loss(self, outputs: Mapping[str, Tensor], batch: ModelBatch) -> dict[str, Tensor]:
        """Mean L2 displacement over waypoints (the same quantity as the Q9 L2 metric)."""
        dist = l2_displacement(outputs["q9_traj"], batch.labels["q9"]["traj"])  # [B, T]
        loss = dist.mean()
        return {"loss": loss, "q9_l2": loss.detach()}
