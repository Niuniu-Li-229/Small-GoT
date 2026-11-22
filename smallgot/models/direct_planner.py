"""S1: direct planner.

Same encoder and inputs as Small-GoT (S3), followed by a single trajectory head.
Trained only with the Q9 label; no intermediate (Q1-Q8) supervision. This is
the "fusion, no GoT" baseline for the core S1 vs S3 comparison (C2, H1).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn

from smallgot.interface import NUM_WAYPOINTS
from smallgot.models.config import HeadConfig, S1Config
from smallgot.models.encoder import SceneEncoder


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
    """Maps a scene vector [B, D] to T waypoints [B, T, 2] in meters."""

    def __init__(self, d_in: int, cfg: HeadConfig, pos_scale: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = mlp_head(d_in, cfg, NUM_WAYPOINTS * 2, dropout)
        self.pos_scale = pos_scale

    def forward(self, x: Tensor) -> Tensor:
        # The network works in scaled units; convert back to meters.
        return self.net(x).view(-1, NUM_WAYPOINTS, 2) / self.pos_scale


class DirectPlanner(nn.Module):
    def __init__(self, config: S1Config | None = None) -> None:
        super().__init__()
        self.config = config or S1Config()
        enc = self.config.encoder
        self.encoder = SceneEncoder(enc)
        self.q9_head = TrajectoryHead(enc.d_model, self.config.q9_head, enc.pos_scale, enc.dropout)

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        scene = self.encoder(batch).scene
        return {"q9_traj": self.q9_head(scene)}

    def compute_loss(self, outputs: Mapping[str, Tensor], batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Mean L2 displacement over waypoints (the same quantity as the Q9 L2 metric)."""
        dist = l2_displacement(outputs["q9_traj"], batch["q9_traj"])  # [B, T]
        loss = dist.mean()
        return {"loss": loss, "q9_l2": loss.detach()}
