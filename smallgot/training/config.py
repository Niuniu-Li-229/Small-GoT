"""Training hyperparameters for S1 and S3.

Both models use the same schedule, selection rule and early stopping. TUNE_GRID (lr x encoder
dropout) was searched for both models on the validation split (seed 0, Q9 selection score).
Reported runs (2026-12-07): S1 uses its grid winner (lr 1e-4, dropout 0.1 -> 0.3); S3 keeps
the defaults (lr 3e-4, dropout 0.1), because its Q9-only winner (lr 1e-4) leaves the Q1-Q4
heads under-trained (see docs/model_results.md). Yuxi's experiment framework owns config
switches, seeding, and logging; it can construct or override this dataclass.

Model selection: after each epoch the validation Q9 L2 (official definition, see
``smallgot.training.compare``) is averaged over the last ``selection_window`` epochs; the
epoch with the lowest average (from ``min_epochs`` on) is kept. Averaging damps the epoch-to-
epoch noise of the small validation split (4 scenarios).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 64
    max_epochs: int = 100
    warmup_ratio: float = 0.03  # fraction of total steps (V2V-LLM/V2V-GoT also use 3%)
    min_lr_ratio: float = 0.01  # cosine decays to lr * min_lr_ratio
    grad_clip_norm: float = 1.0
    # Q9 L2 average, official definition (lower is better). Runs before 2026-12-07 used
    # "val_q9_l2_avg" (single waypoint at 1/2/3 s) with selection_window=1.
    early_stop_metric: str = "val_q9_l2_official_avg"
    selection_window: int = 3  # epochs averaged for model selection (1 = no averaging)
    early_stop_patience: int = 10  # epochs without improvement
    # Only epochs from the min_epochs-th on (1-based) can be selected or count towards early stopping. Q9 is
    # the selection metric, but in S3 it converges before the perception heads (Q1-Q4) do.
    # S3 (and S4) use S3_MIN_EPOCHS; S1 has no perception heads and uses 0.
    min_epochs: int = 0
    seeds: tuple[int, ...] = (0, 1, 2)  # plan: 3 seeds for every trained experiment
    device: str = "auto"  # "auto" -> cuda, then mps, then cpu
    num_workers: int = 0  # data_interface.md: worker processes are slower on macOS


S3_MIN_EPOCHS = 25

# Per-model tuning grid (validation split only, seed 0), identical for S1 and S3.
TUNE_GRID: dict[str, tuple[float, ...]] = {"lr": (3e-4, 1e-4), "dropout": (0.1, 0.3)}


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with no weight decay on biases, norms, and embeddings."""
    skip = (nn.Embedding, nn.LayerNorm)
    decay, no_decay = [], []
    for module in model.modules():
        for p in module.parameters(recurse=False):
            if not p.requires_grad:
                continue
            if isinstance(module, skip) or p.ndim < 2:
                no_decay.append(p)
            else:
                decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup, then cosine decay to lr * min_lr_ratio. Step once per batch."""
    warmup = max(1, int(cfg.warmup_ratio * total_steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
