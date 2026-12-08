from torch import nn

from smallgot.models.adapter import OTHER_CAV_PLAN_HEADS, OWN_PLAN_HEADS, AskerFrame, ModelBatch, prepare_batch
from smallgot.models.config import (
    ENCODER_SWEEP,
    PARAM_MATCH_TOLERANCE,
    HeadConfig,
    S1Config,
    S3Config,
    match_s1_to_param_count,
    matched_s1_config,
)
from smallgot.models.direct_planner import DirectPlanner
from smallgot.models.encoder import EncodedScene, EncoderConfig, SceneEncoder
from smallgot.models.small_got import SmallGoT


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (reported to show S1 and S3 are comparable in size)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "AskerFrame",
    "DirectPlanner",
    "ModelBatch",
    "OTHER_CAV_PLAN_HEADS",
    "OWN_PLAN_HEADS",
    "prepare_batch",
    "ENCODER_SWEEP",
    "EncodedScene",
    "EncoderConfig",
    "HeadConfig",
    "PARAM_MATCH_TOLERANCE",
    "S1Config",
    "S3Config",
    "SceneEncoder",
    "SmallGoT",
    "count_parameters",
    "match_s1_to_param_count",
    "matched_s1_config",
]
