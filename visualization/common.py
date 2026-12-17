"""Shared helpers for the visualization export scripts.

Run the scripts from the repository root, e.g.
    conda run -n smallgot python -m visualization.export_data
    conda run -n smallgot python -m visualization.train_snapshots
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPO = ROOT.parent
CHECKPOINT = REPO / "results" / "s3" / "seed0" / "best.pt"

# Test-split indices shown in the page (TorchSmallGoT("test")[i]); picked from the labels only.
SAMPLES = [
    (43, "Report example (scenario 0, t=21, asker = CAV_EGO)"),
]

MOTION = ["moving forward", "turning left", "turning right", "staying"]
SPEED = ["fast", "moderate", "slow", "very slow", "stop"]
STEER = ["left", "slightly left", "straight", "slightly right", "right"]


def one_batch(ds, i: int) -> dict:
    """A batch of one sample, collated like the DataLoader does."""
    return default_collate([ds[i]])


def tolist(x, nd: int = 4):
    """Tensor -> nested lists rounded to `nd` decimals (keeps the JSON small)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.dtype == torch.bool:
            return x.tolist()
        if x.dtype in (torch.int64, torch.int32):
            return x.tolist()
        return torch.round(x.double(), decimals=nd).tolist()  # float64, so 0.2 stays 0.2 in the JSON
    return x


def write_js(name: str, var: str, obj) -> Path:
    """Write `window.<var> = {...};` so index.html can load it from file:// without a server."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.js"
    path.write_text(f"window.{var} = " + json.dumps(obj, separators=(",", ":")) + ";\n")
    return path
