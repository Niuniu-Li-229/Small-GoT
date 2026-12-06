"""Scene encoder shared by every model variant (S1-S5).

S1 (direct planner) and S3 (Small-GoT) use the exact same encoder and encoder inputs, so the
only difference between them is the GoT structure. The encoder reads ``ModelBatch.encoder``
(docs/data_interface.md section 4.1), never ``head_only``: ``own_plan`` cannot reach it, and
neither can the other CAV's shared plan (V2V-GoT gives it only to Q6). The legacy option
``EncoderConfig.other_cav_plan_input`` restores the old behaviour, where the plan was part of
the other-CAV token; it exists only to load runs trained before 2026-12-05.

Token layout: ``[asker, other_cav, det(t-1)_1..N, det(t)_1..N]``

* asker token: the asker's motion (its t-1 pose; at t it sits at the origin of the asker
  frame), whether a real t-1 frame exists, and whether the asker is the ego car or CAV1.
* other-CAV token: the other CAV's poses at t-1 and t (plus its shared plan in the legacy
  option). Masked out when there is no other CAV (S2).
* detection tokens: box geometry, score, frame (t-1 / t) and whether the asker itself
  detected the box. The t-1 slot is masked when there is no real previous frame.

No positional encoding is used: detections form an unordered set, so the encoder is
permutation-invariant over them. Inputs are expected in the asker frame (see adapter.py),
but the encoder works in any frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from smallgot.models.constants import CURRENT, NUM_FRAMES, NUM_WAYPOINTS

TOKEN_ASKER, TOKEN_CAV, TOKEN_DET = 0, 1, 2
DET_FEAT_DIM = 9  # x, y, z, l, w, h, sin(yaw), cos(yaw), score
ASKER_FEAT_DIM = 5  # previous x, y, sin(yaw), cos(yaw); has_prev
CAV_FEAT_DIM = 2 * 4  # two poses (x, y, sin, cos)
CAV_PLAN_DIM = NUM_WAYPOINTS * 2  # legacy only: the other CAV's planned trajectory


@dataclass
class EncoderConfig:
    kind: str = "transformer"  # "transformer" or "deepsets" (proposal fallback)
    d_model: int = 128
    num_layers: int = 3
    num_heads: int = 4
    ff_dim: int = 256
    dropout: float = 0.1
    # Inputs are multiplied by these before the MLPs (metres -> roughly [-1, 1]).
    pos_scale: float = 1.0 / 50.0  # x, y positions and trajectories
    size_scale: float = 1.0 / 5.0  # z, l, w, h
    # Legacy: also feed the other CAV's shared plan into the encoder (every head and S1 could
    # then read it). True only for the runs trained before 2026-12-05 (results/s1, results/s3).
    other_cav_plan_input: bool = False


@dataclass
class EncodedScene:
    det_tokens: Tensor  # [B, N_MAX, D] detections at frame t (same order as the labels), zeros on padding
    det_valid: Tensor  # [B, N_MAX] bool
    asker_token: Tensor  # [B, D]
    cav_token: Tensor  # [B, D], zeros when there is no other CAV
    cav_valid: Tensor  # [B] bool
    scene: Tensor  # [B, D] global summary used by planning heads


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


def _pose_feats(state: Tensor, pos_scale: float) -> Tensor:
    """[..., 3] (x, y, yaw) -> [..., 4] (scaled x, y, sin, cos)."""
    return torch.cat([state[..., :2] * pos_scale, torch.sin(state[..., 2:3]), torch.cos(state[..., 2:3])], -1)


def _used_slots(mask: Tensor) -> int:
    """Number of leading detection slots that hold a real box in at least one sample."""
    any_valid = mask.any(0)
    if not any_valid.any():
        return 0
    return int(torch.nonzero(any_valid).max()) + 1


class TokenEmbedder(nn.Module):
    """Turns encoder inputs into a token sequence and a validity mask."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.det_mlp = mlp(DET_FEAT_DIM, d, d, cfg.dropout)
        self.frame_emb = nn.Embedding(NUM_FRAMES, d)
        self.by_asker_emb = nn.Embedding(2, d)  # 1 = detected by the asker itself
        self.asker_mlp = mlp(ASKER_FEAT_DIM, d, d, cfg.dropout)
        self.asker_id_emb = nn.Embedding(2, d)  # 0 = ego, 1 = CAV1
        self.cav_mlp = mlp(CAV_FEAT_DIM + (CAV_PLAN_DIM if cfg.other_cav_plan_input else 0), d, d, cfg.dropout)
        self.type_emb = nn.Embedding(3, d)

    def forward(self, enc: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, int]:
        """Returns tokens [B, 2 + 2n, D], valid mask [B, 2 + 2n] (True = real), and n.

        Only the first n detection slots (the largest count in the batch) are embedded;
        the rest are padding in every sample.
        """
        c = self.cfg
        mask = enc["det_mask"].clone()  # [B, 2, N_MAX]
        has_prev = enc["has_prev"].bool()
        mask[:, 0] &= has_prev.unsqueeze(-1)  # no real t-1 frame -> drop the copied slot
        n = _used_slots(mask.flatten(0, 1))
        boxes, mask = enc["det_boxes"][:, :, :n], mask[:, :, :n]

        yaw = boxes[..., 6:7]
        feats = torch.cat([
            boxes[..., :2] * c.pos_scale, boxes[..., 2:6] * c.size_scale,
            torch.sin(yaw), torch.cos(yaw), enc["det_score"][:, :, :n, None],
        ], -1)
        by_asker = (enc["det_source"][:, :, :n] == enc["asker_id"].view(-1, 1, 1)).long()
        frame = torch.arange(NUM_FRAMES, device=boxes.device).view(1, NUM_FRAMES, 1).expand_as(by_asker)
        det = (self.det_mlp(feats) + self.frame_emb(frame) + self.by_asker_emb(by_asker)
               + self.type_emb.weight[TOKEN_DET])
        det = det.flatten(1, 2)  # [B, 2n, D], t-1 slots first
        det_valid = mask.flatten(1, 2)

        prev = _pose_feats(enc["asker_state"][:, 0], c.pos_scale) * has_prev.unsqueeze(-1)
        asker_in = torch.cat([prev, has_prev.float().unsqueeze(-1)], -1)
        asker = (self.asker_mlp(asker_in) + self.asker_id_emb(enc["asker_id"].long())
                 + self.type_emb.weight[TOKEN_ASKER])

        cav_in = _pose_feats(enc["other_cav_state"], c.pos_scale).flatten(1)
        if c.other_cav_plan_input:  # legacy runs only
            cav_in = torch.cat([cav_in, enc["other_cav_plan"].flatten(1) * c.pos_scale], -1)
        cav = self.cav_mlp(cav_in) + self.type_emb.weight[TOKEN_CAV]
        cav_valid = enc["other_cav_valid"].bool()

        tokens = torch.cat([asker.unsqueeze(1), cav.unsqueeze(1), det], 1)
        valid = torch.cat([torch.ones_like(cav_valid).unsqueeze(1), cav_valid.unsqueeze(1), det_valid], 1)
        return tokens, valid, n


class SceneEncoder(nn.Module):
    """Transformer (default) or DeepSets encoder over asker, other-CAV and detection tokens."""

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

    def encode(self, batch) -> EncodedScene:
        """Encode a ``ModelBatch``; the legacy option also passes the other CAV's plan in."""
        enc = batch.encoder
        if self.cfg.other_cav_plan_input:
            enc = {**enc, "other_cav_plan": batch.head_only["other_cav_plan"]}
        return self(enc)

    def forward(self, enc: Mapping[str, Tensor]) -> EncodedScene:
        if "own_plan" in enc:
            raise ValueError("own_plan must never be an encoder input")
        if "other_cav_plan" in enc and not self.cfg.other_cav_plan_input:
            raise ValueError("other_cav_plan is a Q6-only input, not an encoder input")
        tokens, valid, n = self.embed(enc)

        if self.cfg.kind == "transformer":
            out = self.out_norm(self.backbone(tokens, src_key_padding_mask=~valid))
            scene = out[:, TOKEN_ASKER]  # the asker token attends to everything
        else:
            out = self.out_norm(self.phi(tokens))
            w = valid.unsqueeze(-1).to(out.dtype)
            scene = self.rho((out * w).sum(1) / w.sum(1).clamp(min=1.0))

        out = out * valid.unsqueeze(-1).to(out.dtype)  # zero padded rows
        b, n_max = enc["det_mask"].shape[0], enc["det_mask"].shape[-1]
        det_tokens = out.new_zeros(b, n_max, out.shape[-1])
        det_tokens[:, :n] = out[:, 2 + n * CURRENT: 2 + n * (CURRENT + 1)]
        return EncodedScene(
            det_tokens=det_tokens,
            det_valid=enc["det_mask"][:, CURRENT].bool(),
            asker_token=out[:, TOKEN_ASKER],
            cav_token=out[:, TOKEN_CAV],
            cav_valid=valid[:, TOKEN_CAV],
            scene=scene,
        )
