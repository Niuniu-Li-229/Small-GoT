"""Smoke test for the PyTorch wrapper (smallgot/data/torch_dataset.py).

Checks: batching nested dicts with DataLoader, shapes and dtypes, no float64 (MPS cannot use it),
moving a batch to the GPU (CUDA or Apple MPS) if available, a full pass with worker processes,
and that own_plan stays out of the encoder inputs.

Usage (from repo root, in an env with torch, e.g. conda env `smallgot`):
  python tools/smoke_test_torch.py [--split val] [--workers 2]
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smallgot.data import N_MAX  # noqa: E402
from smallgot.data.torch_dataset import TorchSmallGoT  # noqa: E402


def tensors(x, prefix=""):
    """Yield (name, tensor) for every tensor in a nested dict."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from tensors(v, f"{prefix}{k}.")
    elif torch.is_tensor(x):
        yield prefix[:-1], x


def to_device(x, device):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.to(device) if torch.is_tensor(x) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    ds = TorchSmallGoT(args.split)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    B = batch["encoder"]["det_boxes"].shape[0]

    # 1-2. batching, shapes
    expect = {"encoder.det_boxes": (B, 2, N_MAX, 7), "encoder.det_mask": (B, 2, N_MAX), "encoder.asker_state": (B, 2, 3),
              "encoder.other_cav_plan": (B, 6, 2), "encoder.has_prev": (B,), "head_only.own_plan": (B, 6, 2),
              "labels.q9.traj": (B, 6, 2), "labels.q8.speed": (B,), "labels.q4.pos": (B, 3, 2), "labels.det_q4": (B, N_MAX),
              "labels.det_q5_future_3s": (B, N_MAX, 2), "labels.q6.notable": (B,)}
    found = dict(tensors(batch))
    for name, shape in expect.items():
        assert tuple(found[name].shape) == shape, f"{name}: {tuple(found[name].shape)} != {shape}"
    assert isinstance(batch["meta"]["asker"], list) and len(batch["meta"]["asker"]) == B
    assert "own_plan" not in batch["encoder"], "own_plan leaked into encoder inputs"
    print(f"1-2. batch of {B}: {len(found)} tensors, shapes OK, meta strings batched as lists")

    # 3. dtypes
    f64 = [n for n, t in found.items() if t.dtype == torch.float64]
    assert not f64, f"float64 tensors (not supported on MPS): {f64}"
    kinds = sorted({str(t.dtype).replace('torch.', '') for t in found.values()})
    print(f"3.   dtypes: {kinds} (no float64)")

    # 4. device
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    on_dev = to_device(batch, device)
    s = on_dev["encoder"]["det_boxes"][on_dev["encoder"]["det_mask"]].sum()
    print(f"4.   moved batch to '{device}' and computed on it: OK ({s.item():.1f})")

    # 5. full pass with worker processes
    t0 = time.time()
    n = 0
    for b in DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers):
        n += b["encoder"]["det_boxes"].shape[0]
    assert n == len(ds), f"saw {n} samples, dataset has {len(ds)}"
    print(f"5.   full '{args.split}' pass with num_workers={args.workers}: {n} samples in {time.time() - t0:.1f} s")
    print("ALL OK")


if __name__ == "__main__":  # required for num_workers > 0 on macOS (spawn start method)
    main()
