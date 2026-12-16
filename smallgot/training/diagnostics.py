"""Test-time interventions on trained S3 models: which inputs does Q9 really depend on?

    python -m smallgot.training.diagnostics                       # results/s3, seeds 0 1 2
    python -m smallgot.training.diagnostics --out runs/diagnostics/s3.json

Each intervention changes one input of the trained model at test time (no retraining) and
re-measures Q8 speed accuracy and Q9 L2 (official definition) on the test split:

    none                 the model as trained (reproduces results/s3)
    q8_true              Q9 receives the ground-truth Q8 class
    q8_other_sample      Q9 receives the ground-truth Q8 class of a random other sample in the batch
    q7_answer_empty      Q8 receives an empty Q7 answer (no flagged object)
    own_plan_cv          every head that reads own_plan gets the constant-velocity extrapolation
                         instead of the true planned trajectory (= the Q9 label)
    no_asker_prev_pose   the encoder gets the asker's t pose in place of its t-1 pose
                         (as if the asker had not moved)

Used for Table 6 of the final report.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from smallgot.models import prepare_batch
from smallgot.models.constants import NUM_SPEED, NUM_STEER
from smallgot.training.config import TrainConfig, resolve_device
from smallgot.training.s5 import load_s3
from smallgot.training.train import make_loader

INTERVENTIONS = ("none", "q8_true", "q8_other_sample", "q7_answer_empty", "own_plan_cv", "no_asker_prev_pose")


def official_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample Q9 L2 as in the official script: mean of the 1 s / 2 s / 3 s averages."""
    d = (pred - target).norm(dim=-1)  # [B, 6]
    return torch.stack([d[:, :2].mean(1), d[:, :4].mean(1), d.mean(1)], 1).mean(1)


@contextmanager
def intervention(model, name: str, labels, generator: torch.Generator):
    """Temporarily patch `model` for one batch."""
    q8_answer, object_answer, config = model._q8_answer, model._object_answer, model.config
    if name == "q8_true":
        model._q8_answer = lambda lab, out: (F.one_hot(labels["q8"]["speed"], NUM_SPEED).float(),
                                             F.one_hot(labels["q8"]["steer"], NUM_STEER).float())
    elif name == "q8_other_sample":
        perm = torch.randperm(len(labels["q8"]["speed"]), generator=generator)
        model._q8_answer = lambda lab, out: (F.one_hot(labels["q8"]["speed"][perm], NUM_SPEED).float(),
                                             F.one_hot(labels["q8"]["steer"][perm], NUM_STEER).float())
    elif name == "q7_answer_empty":
        def empty_q7(lab, out, node, q4, det_xy):
            answer = object_answer(lab, out, node, q4, det_xy)
            return torch.zeros_like(answer) if node == "q7" else answer
        model._object_answer = empty_q7
    elif name == "own_plan_cv":
        model.config = replace(config, own_plan_source="constant_velocity")
    try:
        yield
    finally:
        model._q8_answer, model._object_answer, model.config = q8_answer, object_answer, config


@torch.no_grad()
def run(model, loader, device, name: str) -> dict[str, float]:
    model.eval()
    g = torch.Generator().manual_seed(0)
    l2, correct, n = 0.0, 0, 0
    for batch in loader:
        mb = prepare_batch(batch, device, other_cav=True)
        if name == "no_asker_prev_pose":
            mb.encoder["asker_state"][:, 0] = mb.encoder["asker_state"][:, 1]
        with intervention(model, name, mb.labels, g):
            out = model(mb)
        l2 += official_l2(out["q9_traj"], mb.labels["q9"]["traj"]).sum().item()
        correct += (out["q8_speed_logits"].argmax(-1) == mb.labels["q8"]["speed"]).sum().item()
        n += mb.batch_size
    return {"q9_l2_official_avg": l2 / n, "q8_speed_acc": correct / n}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--s3-runs", default="results/s3")
    p.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--interventions", nargs="+", default=list(INTERVENTIONS), choices=INTERVENTIONS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/diagnostics/s3.json")
    args = p.parse_args(argv)

    dev = resolve_device(args.device)
    loader = make_loader("test", TrainConfig(batch_size=256), shuffle=False, seed=0)
    per_seed = {name: [] for name in args.interventions}
    for seed in args.seed:
        model = load_s3(Path(args.s3_runs) / f"seed{seed}", graph="full", device=dev)
        for name in args.interventions:
            per_seed[name].append(run(model, loader, dev, name))
            print(f"seed{seed} {name:20s} {per_seed[name][-1]}", flush=True)

    summary = {}
    print(f"\n{'intervention':20s} {'Q8 speed acc':>14s} {'Q9 L2 avg (m)':>15s}")
    for name, rows in per_seed.items():
        acc = [r["q8_speed_acc"] for r in rows]
        l2 = [r["q9_l2_official_avg"] for r in rows]
        summary[name] = {"q8_speed_acc_mean": float(np.mean(acc)), "q9_l2_mean": float(np.mean(l2)),
                         "q9_l2_std": float(np.std(l2)), "per_seed": rows}
        print(f"{name:20s} {np.mean(acc):14.3f} {np.mean(l2):9.2f} ± {np.std(l2):.2f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
