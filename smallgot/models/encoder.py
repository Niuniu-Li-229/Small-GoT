"""Scene encoder shared by every model variant (S1-S5).

S1 (direct planner) and S3 (Small-GoT) must use the exact same encoder and
inputs, so that the only difference between them is the GoT structure.

Token layout fed to the encoder:  [ego, cav, obj_1, ..., obj_N]
* ego token: ego motion state (and optionally the ego reference plan).
* cav token: other CAV pose + its shared planned trajectory.
* obj tokens: one per detected box, with frame / source / class embeddings.

No positional encoding is used: objects form an unordered set, so the encoder
is permutation-invariant over objects by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from smallgot.interface import (
    CAV_STATE_DIM,
    CAV_STATE_NAMES,
    EGO_STATE_DIM,
    EGO_STATE_NAMES,
    NUM_FRAMES,
    NUM_OBJ_CLASSES,
    NUM_SOURCES,
    NUM_WAYPOINTS,
    OBJ_FEAT_DIM,
    OBJ_FEAT_NAMES,
)

TOKEN_EGO, TOKEN_CAV, TOKEN_OBJ = 0, 1, 2


@dataclass
class EncoderConfig:
    kind: str = "transformer"  # "transformer" or "deepsets" (proposal fallback)
    d_model: int = 128
    num_layers: int = 3
    num_heads: int = 4
    ff_dim: int = 256
    dropout: float = 0.1
    # Metric inputs are multiplied by this before the MLPs (meters -> ~[-1, 1]).
    pos_scale: float = 1.0 / 50.0
    # Off until the team decides whether the ego reference plan leaks Q9.
    use_ego_ref_plan: bool = False


@dataclass
class EncodedScene:
    obj_tokens: Tensor  # [B, N, D], zeros on padded rows
    obj_valid: Tensor  # [B, N] bool
    ego_token: Tensor  # [B, D]
    cav_token: Tensor  # [B, D]
    scene: Tensor  # [B, D] global summary used by planning heads


def _scale_vector(names: tuple[str, ...], pos_scale: float) -> Tensor:
    """pos_scale for metric entries, 1.0 for sin/cos entries."""
    return torch.tensor([1.0 if n.startswith(("sin_", "cos_")) else pos_scale for n in names])


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class TokenEmbedder(nn.Module):
    """Turns raw batch fields into a token sequence and a validity mask."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg

        self.register_buffer("obj_scale", _scale_vector(OBJ_FEAT_NAMES, cfg.pos_scale), persistent=False)
        self.register_buffer("ego_scale", _scale_vector(EGO_STATE_NAMES, cfg.pos_scale), persistent=False)
        self.register_buffer("cav_scale", _scale_vector(CAV_STATE_NAMES, cfg.pos_scale), persistent=False)

        self.obj_mlp = mlp(OBJ_FEAT_DIM, d, d, cfg.dropout)
        self.frame_emb = nn.Embedding(NUM_FRAMES, d)
        self.source_emb = nn.Embedding(NUM_SOURCES, d)
        self.class_emb = nn.Embedding(NUM_OBJ_CLASSES, d)

        ego_in = EGO_STATE_DIM + (NUM_WAYPOINTS * 2 if cfg.use_ego_ref_plan else 0)
        self.ego_mlp = mlp(ego_in, d, d, cfg.dropout)
        self.cav_mlp = mlp(CAV_STATE_DIM + NUM_WAYPOINTS * 2, d, d, cfg.dropout)

        self.type_emb = nn.Embedding(3, d)

    def forward(self, batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        """Returns tokens [B, 2 + N, D] and valid mask [B, 2 + N] (True = real)."""
        s = self.cfg.pos_scale

        obj = self.obj_mlp(batch["obj_feats"] * self.obj_scale)
        obj = obj + self.frame_emb(batch["obj_frame"]) + self.source_emb(batch["obj_source"])
        obj = obj + self.class_emb(batch["obj_class"]) + self.type_emb.weight[TOKEN_OBJ]

        ego_in = batch["ego_state"] * self.ego_scale
        if self.cfg.use_ego_ref_plan:
            ego_in = torch.cat([ego_in, batch["ego_ref_plan"].flatten(1) * s], dim=-1)
        ego = self.ego_mlp(ego_in) + self.type_emb.weight[TOKEN_EGO]

        cav_in = torch.cat([batch["cav_state"] * self.cav_scale, batch["cav_plan"].flatten(1) * s], dim=-1)
        cav = self.cav_mlp(cav_in) + self.type_emb.weight[TOKEN_CAV]

        tokens = torch.cat([ego.unsqueeze(1), cav.unsqueeze(1), obj], dim=1)
        ego_valid = torch.ones_like(batch["cav_valid"])
        valid = torch.cat(
            [ego_valid.unsqueeze(1), batch["cav_valid"].unsqueeze(1), batch["obj_valid"]], dim=1
        )
        return tokens, valid


class SceneEncoder(nn.Module):
    """Transformer (default) or DeepSets encoder over ego, CAV, and object tokens."""

    def __init__(self, cfg: EncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EncoderConfig()
        d = self.cfg.d_model
        self.embed = TokenEmbedder(self.cfg)

        if self.cfg.kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=self.cfg.num_heads,
                dim_feedforward=self.cfg.ff_dim,
                dropout=self.cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.backbone = nn.TransformerEncoder(
                layer, num_layers=self.cfg.num_layers, enable_nested_tensor=False
            )
        elif self.cfg.kind == "deepsets":
            # phi: shared per-token MLP; rho: MLP on the masked mean.
            self.phi = mlp(d, self.cfg.ff_dim, d, self.cfg.dropout)
            self.rho = mlp(d, self.cfg.ff_dim, d, self.cfg.dropout)
        else:
            raise ValueError(f"unknown encoder kind: {self.cfg.kind!r}")

        self.out_norm = nn.LayerNorm(d)

    def forward(self, batch: Mapping[str, Any]) -> EncodedScene:
        tokens, valid = self.embed(batch)

        if self.cfg.kind == "transformer":
            out = self.backbone(tokens, src_key_padding_mask=~valid)
            out = self.out_norm(out)
            scene = out[:, 0]  # the ego token attends to everything
        else:
            out = self.out_norm(self.phi(tokens))
            w = valid.unsqueeze(-1).to(out.dtype)
            pooled = (out * w).sum(1) / w.sum(1).clamp(min=1.0)
            scene = self.rho(pooled)

        out = out * valid.unsqueeze(-1).to(out.dtype)  # zero padded rows
        return EncodedScene(
            obj_tokens=out[:, 2:],
            obj_valid=batch["obj_valid"],
            ego_token=out[:, 0],
            cav_token=out[:, 1],
            scene=scene,
        )
