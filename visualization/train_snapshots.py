"""Retrain S3 (seed 0, same settings as results/s3/seed0) and record how its answers change.

The real training run kept only best.pt, so the page cannot show the model at earlier steps.
This script repeats the same training (same config, optimizer, LR schedule, seed) for a fixed
number of epochs and, at chosen steps, runs the model in eval mode on

* the six SAMPLES (Q4 probabilities, Q8 class probabilities, Q9 trajectory, node losses), and
* a fixed 512-sample subset of the validation split (mean node losses, Q9 L2).

It writes visualization/data/training.js. It does not touch results/ or runs/.
MPS training is not bit-for-bit reproducible, so the curves are close to, not identical to,
results/s3/seed0/metrics.jsonl (which the page also shows).

    conda run -n smallgot python -m visualization.train_snapshots --epochs 40
"""

from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from smallgot.data.torch_dataset import TorchSmallGoT
from smallgot.models.adapter import prepare_batch
from smallgot.training.config import (S3_MIN_EPOCHS, TrainConfig, build_optimizer, build_scheduler,
                                      resolve_device)
from smallgot.training.train import build_model, set_seed
from visualization.common import SAMPLES, one_batch, tolist, write_js

NODES = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"]


def official_l2(pred, target):
    d = (pred - target).norm(dim=-1)  # [B, 6]
    return torch.stack([d[:, :i + 1].mean(1) for i in (1, 3, 5)], 1).mean(1)  # [B]


@torch.no_grad()
def snapshot(model, sample_batches, val_loader, device):
    model.eval()
    samples = []
    for mb in sample_batches:
        out = model(mb)
        losses = model.compute_loss(out, mb)
        valid = out["det_valid"][0]
        samples.append({
            "q4_prob": tolist(torch.sigmoid(out["q4_logit"][0][valid]), 3),
            "q8_speed": tolist(out["q8_speed_logits"][0].softmax(-1), 3),
            "q8_steer": tolist(out["q8_steer_logits"][0].softmax(-1), 3),
            "q9": tolist(out["q9_traj"][0], 2),
            "losses": {k: round(losses[f"loss_{k}"].item(), 4) for k in NODES if f"loss_{k}" in losses},
            "l2": round(official_l2(out["q9_traj"], mb.labels["q9"]["traj"]).item(), 3),
        })
    sums, n, batches = {}, 0, 0
    for batch in val_loader:
        mb = prepare_batch(batch, device)
        out = model(mb)
        losses = model.compute_loss(out, mb)
        for k in NODES + [""]:
            key = f"loss_{k}" if k else "loss"
            if key in losses:
                sums[key] = sums.get(key, 0.0) + losses[key].item()
        sums["l2"] = sums.get("l2", 0.0) + official_l2(out["q9_traj"], mb.labels["q9"]["traj"]).sum().item()
        n += mb.batch_size
        batches += 1
    val = {k: round(v / (n if k == "l2" else batches), 4) for k, v in sums.items()}
    model.train()
    return {"samples": samples, "val": val}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    cfg = TrainConfig(min_epochs=S3_MIN_EPOCHS)
    device = resolve_device(cfg.device)
    set_seed(0)
    model = build_model("s3").to(device)
    g = torch.Generator().manual_seed(0)
    train_loader = DataLoader(TorchSmallGoT("train"), batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0, generator=g)
    val_ds = TorchSmallGoT("val")
    val_idx = list(range(0, len(val_ds), max(1, len(val_ds) // 512)))[:512]
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=128, shuffle=False)
    test_ds = TorchSmallGoT("test")
    sample_batches = [prepare_batch(one_batch(test_ds, i), device) for i, _ in SAMPLES]

    steps_per_epoch = len(train_loader)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, total_steps=steps_per_epoch * cfg.max_epochs)
    early = {0, 5, 10, 20, 40, 80, 120}
    snaps, step_log = [], []

    def take(step, epoch):
        s = snapshot(model, sample_batches, val_loader, device)
        s.update({"step": step, "epoch": round(epoch, 3), "lr": scheduler.get_last_lr()[0]})
        snaps.append(s)
        print(f"snapshot step {step:5d}  val loss {s['val']['loss']:.3f}  val L2 {s['val']['l2']:.3f}", flush=True)

    step, acc = 0, {}
    take(0, 0.0)
    model.train()
    for epoch in range(args.epochs):
        t0 = time.time()
        for batch in train_loader:
            mb = prepare_batch(batch, device)
            losses = model.compute_loss(model(mb), mb)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            for k in NODES + [""]:
                key = f"loss_{k}" if k else "loss"
                if key in losses:
                    acc[key] = acc.get(key, 0.0) + losses[key].item()
            if step % 10 == 0:  # mean of the last 10 training batches
                step_log.append({"step": step, **{k: round(v / 10, 4) for k, v in acc.items()}})
                acc = {}
            if step in early:
                take(step, step / steps_per_epoch)
        take(step, epoch + 1)
        print(f"epoch {epoch + 1} done in {time.time() - t0:.0f}s", flush=True)
        write_js("training", "TRAINING", {  # rewrite each epoch so a partial run is still usable
            "steps_per_epoch": steps_per_epoch, "batch_size": cfg.batch_size, "epochs_done": epoch + 1,
            "val_subset": len(val_idx), "acc_fixed": True, "snapshots": snaps, "train_steps": step_log,
        })


if __name__ == "__main__":
    main()
