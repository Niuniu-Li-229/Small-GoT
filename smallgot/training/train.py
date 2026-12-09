"""Train S1 (direct planner), S3 (Small-GoT) or S4, select on validation, export test answers.

    python -m smallgot.training.train --model s3 --seed 0 1 2 --lr 3e-4 --dropout 0.1
    python -m smallgot.training.train --model s4 --seed 0 1 2                         # S4, S3's settings
    python -m smallgot.training.train --model s1 --seed 0 --epochs 1 --max-steps 20   # smoke run

S4 (simplified perception, V2V-GoT Fig. 4b) is S3 trained with the paper's extra "Q4 without
context" samples and tested on the simplified perception graph (``SmallGoT`` docstring). It uses
S3's settings; validation, model selection and test all run on the S4 graph.

Both models use the same data splits (train / val = VAL_SCENARIOS / test), schedule and
selection rule (lowest validation Q9 L2, official definition, averaged over the last
``selection_window`` epochs; see ``TrainConfig``). The learning rate and dropout come from the
same per-model grid (``TUNE_GRID``). Validation and test run in eval mode: S3 then passes its
*own* answers between heads, as at test time in the paper. S1 is built with
``matched_s1_config`` so it has about as many parameters as S3.

Outputs in ``<out_dir>/<model>/seed<k>/``:
    config.json             model + training config and parameter count
    metrics.jsonl           one line per epoch (train losses, validation metrics, lr, selection score)
    best.pt                 weights of the selected epoch
    test_predictions.jsonl  one line per test sample: meta + answers (ego(t) frame, metres)
    test_metrics.json       Q9 L2 (both definitions), Q8 metrics and node losses on the test split

Yuxi's experiment framework can call ``train()`` directly with its own configs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from smallgot.models import (
    DirectPlanner,
    EncoderConfig,
    S3Config,
    SmallGoT,
    count_parameters,
    matched_s1_config,
    prepare_batch,
)
from smallgot.training.config import (
    S3_MIN_EPOCHS,
    TrainConfig,
    build_optimizer,
    build_scheduler,
    resolve_device,
)

L2_STEPS = {"1s": 1, "2s": 3, "3s": 5}  # waypoint index of 1 s, 2 s and 3 s (0.5 s spacing)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(name: str, s3_config: S3Config | None = None) -> nn.Module:
    """'s1', 's3' or 's4'. S1 shares S3's encoder config and is sized to S3's parameter count.

    S4 is S3's config on the simplified perception graph (same modules, so the same size).
    """
    s3_config = s3_config or S3Config()
    if name == "s3":
        return SmallGoT(s3_config)
    if name == "s4":
        return SmallGoT(replace(s3_config, graph="simplified_perception"))
    if name == "s1":
        return DirectPlanner(matched_s1_config(s3_config))
    raise ValueError(f"unknown model {name!r} (expected 's1', 's3' or 's4')")


def make_loader(split: str, cfg: TrainConfig, shuffle: bool, seed: int, **dataset_kwargs) -> DataLoader:
    from smallgot.data.torch_dataset import TorchSmallGoT  # needs the downloaded data

    g = torch.Generator().manual_seed(seed)
    return DataLoader(TorchSmallGoT(split, **dataset_kwargs), batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, generator=g)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def q9_l2_sums(pred: Tensor, target: Tensor) -> dict[str, float]:
    """Summed Q9 L2 (m) over the batch, for averaging later, in both definitions.

    ``q9_l2_{1s,2s,3s,avg}``: error of the single waypoint at 1/2/3 s ("point").
    ``q9_l2_official_{1s,2s,3s,avg}``: mean error over all waypoints up to 1/2/3 s, as in the
    official evaluation script. "avg" is the mean of the three in both.
    """
    d = (pred - target).norm(dim=-1)  # [B, 6]
    out = {f"q9_l2_{k}": d[:, i].sum().item() for k, i in L2_STEPS.items()}
    out["q9_l2_avg"] = d[:, list(L2_STEPS.values())].mean(1).sum().item()
    official = torch.stack([d[:, :i + 1].mean(1) for i in L2_STEPS.values()], 1)  # [B, 3]
    out.update({f"q9_l2_official_{k}": official[:, j].sum().item() for j, k in enumerate(L2_STEPS)})
    out["q9_l2_official_avg"] = official.mean(1).sum().item()
    return out


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, other_cav: bool = True) -> dict[str, float]:
    """Eval-mode metrics (S3 uses its own answers as context). Losses are means over batches."""
    model.eval()
    sums: dict[str, float] = {}
    n, batches = 0, 0
    for batch in loader:
        mb = prepare_batch(batch, device, other_cav=other_cav)
        out = model(mb)
        losses = model.compute_loss(out, mb)
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        batches += 1
        for k, v in q9_l2_sums(out["q9_traj"], mb.labels["q9"]["traj"]).items():
            sums[k] = sums.get(k, 0.0) + v
        if "q8_speed_logits" in out:
            speed, steer = out["q8_speed_logits"].argmax(-1), out["q8_steer_logits"].argmax(-1)
            gt_speed, gt_steer = mb.labels["q8"]["speed"], mb.labels["q8"]["steer"]
            sums["q8_speed_acc"] = sums.get("q8_speed_acc", 0.0) + (speed == gt_speed).sum().item()
            sums["q8_steer_acc"] = sums.get("q8_steer_acc", 0.0) + (steer == gt_steer).sum().item()
            # Paper's Q8 metric: |speed index error| + |steering index error| per sample.
            sums["q8_l1"] = sums.get("q8_l1", 0.0) + (
                (speed - gt_speed).abs() + (steer - gt_steer).abs()).sum().item()
        n += mb.batch_size
    per_sample = {k for k in sums if k.startswith(("q9_l2_", "q8_"))}
    return {k: v / (n if k in per_sample else batches) for k, v in sums.items()}


def _to_list(x: Any, i: int) -> Any:
    if isinstance(x, dict):
        return {k: _to_list(v, i) for k, v in x.items()}
    return x[i].tolist()


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, path: Path, other_cav: bool = True) -> int:
    """Write one JSON line per sample: {scenario, t, asker, answers} with answers in ego(t)."""
    model.eval()
    count = 0
    with open(path, "w") as f:
        for batch in loader:
            mb = prepare_batch(batch, device, other_cav=other_cav)
            answers = model.to_answers(model(mb), mb)
            answers = {k: {kk: vv.cpu() for kk, vv in v.items()} for k, v in answers.items()}
            meta = batch["meta"]
            for i in range(mb.batch_size):
                rec = {"scenario": int(meta["scenario"][i]), "t": int(meta["t"][i]),
                       "asker": meta["asker"][i], "answers": _to_list(answers, i)}
                f.write(json.dumps(rec) + "\n")
                count += 1
    return count


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    model_name: str,
    seed: int = 0,
    cfg: TrainConfig | None = None,
    s3_config: S3Config | None = None,
    out_dir: str | Path = "runs",
    max_steps: int | None = None,
    dataset_kwargs: dict | None = None,
    eval_test: bool = True,
) -> dict[str, Any]:
    """Train one model with one seed. Returns the best validation and the test metrics.

    Args:
        max_steps: stop each epoch after this many batches (smoke runs only).
        dataset_kwargs: passed to TorchSmallGoT, e.g. {"own_sensors_only": True} for S2.
        eval_test: False for tuning runs, so that settings are chosen on validation only
            (writes val_metrics.json instead of the test outputs).
    """
    cfg = cfg or TrainConfig()
    if s3_config is not None and s3_config.graph == "simplified_prediction":
        raise ValueError("S5 (simplified prediction) is not trained: it tests the S3 checkpoints, "
                         "see smallgot.training.s5")
    dataset_kwargs = dataset_kwargs or {}
    other_cav = not dataset_kwargs.get("own_sensors_only", False)
    device = resolve_device(cfg.device)
    run_dir = Path(out_dir) / model_name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    model = build_model(model_name, s3_config).to(device)
    train_loader = make_loader("train", cfg, True, seed, **dataset_kwargs)
    val_loader = make_loader("val", cfg, False, seed, **dataset_kwargs)

    steps_per_epoch = min(len(train_loader), max_steps or math.inf)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, total_steps=steps_per_epoch * cfg.max_epochs)
    (run_dir / "config.json").write_text(json.dumps({
        "model": model_name, "seed": seed, "parameters": count_parameters(model), "device": str(device),
        "train": asdict(cfg), "model_config": asdict(model.config), "dataset_kwargs": dataset_kwargs,
    }, indent=2, default=str))

    metric = cfg.early_stop_metric.removeprefix("val_")
    best, best_epoch, best_raw, bad_epochs, history = math.inf, -1, math.nan, 0, []
    log = open(run_dir / "metrics.jsonl", "w")
    for epoch in range(cfg.max_epochs):
        model.train()
        t0, sums, steps = time.time(), {}, 0
        for batch in train_loader:
            if steps >= steps_per_epoch:
                break
            mb = prepare_batch(batch, device, other_cav=other_cav)
            losses = model.compute_loss(model(mb), mb)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if cfg.grad_clip_norm:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            steps += 1

        val = evaluate(model, val_loader, device, other_cav)
        history.append(val[metric])
        window = max(1, min(cfg.selection_window, cfg.max_epochs))
        score = sum(history[-window:]) / window  # mean over this epoch and the window - 1 before it
        # epoch is 0-based; the window must be full and end at or after the min_epochs-th epoch.
        eligible = epoch >= max(cfg.min_epochs, window) - 1
        improved = eligible and score < best
        if improved:
            best, best_epoch, best_raw, bad_epochs = score, epoch, val[metric], 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        elif eligible:
            bad_epochs += 1
        record = {"epoch": epoch, "time_s": round(time.time() - t0, 1), "lr": scheduler.get_last_lr()[0],
                  **{f"train_{k}": v / max(steps, 1) for k, v in sums.items()},
                  **{f"val_{k}": v for k, v in val.items()},
                  "selection_score": score if eligible else None, "best": improved}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"[{model_name} seed{seed}] epoch {epoch:3d}  train loss {record['train_loss']:.3f}  "
              f"val {metric} {val[metric]:.3f}" + (f"  (mean of {window}: {score:.3f})" if eligible else "")
              + f"{'  *' if improved else ''}  ({record['time_s']}s)", flush=True)
        if bad_epochs >= cfg.early_stop_patience:
            break
    log.close()

    selection = {"best_epoch": best_epoch, f"val_{metric}": best_raw, "val_selection_score": best,
                 "selection_window": window}
    if not eval_test:
        (run_dir / "val_metrics.json").write_text(json.dumps(selection, indent=2))
        print(f"[{model_name} seed{seed}] best epoch {best_epoch}; val selection score {best:.3f}")
        return selection

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test_loader = make_loader("test", cfg, False, seed, **dataset_kwargs)
    test = evaluate(model, test_loader, device, other_cav)
    predict(model, test_loader, device, run_dir / "test_predictions.jsonl", other_cav)
    result = {**selection, **{f"test_{k}": v for k, v in test.items()}}
    (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))
    # Test numbers are written to test_metrics.json only, not printed, so that the log of a run can be
    # read while choosing settings without seeing test results.
    print(f"[{model_name} seed{seed}] best epoch {best_epoch}; val selection score {best:.3f}; "
          f"test metrics in {run_dir / 'test_metrics.json'}")
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["s1", "s3", "s4"], required=True)
    p.add_argument("--seed", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=None, help="override TrainConfig.max_epochs")
    p.add_argument("--max-steps", type=int, default=None, help="batches per epoch (smoke runs)")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--min-epochs", type=int, default=None,
                   help=f"first epoch that may be selected (default: {S3_MIN_EPOCHS} for s3 and s4, 0 for s1)")
    p.add_argument("--lr", type=float, default=None, help="default: TrainConfig.lr")
    p.add_argument("--dropout", type=float, default=None, help="encoder and head dropout (default: EncoderConfig)")
    p.add_argument("--q8-plan-embed", action=argparse.BooleanOptionalAction, default=True,
                   help="S3 / S4 only: Q8 reads own_plan through its own embedding")
    p.add_argument("--cv-residual", action="store_true",
                   help="supplementary: Q9 = constant-velocity extrapolation + learned correction")
    p.add_argument("--own-plan-source", choices=["true", "constant_velocity"], default="true",
                   help="supplementary (S3): replace own_plan with the constant-velocity extrapolation")
    p.add_argument("--val-only", action="store_true", help="tuning run: never touch the test split")
    args = p.parse_args(argv)
    cfg = TrainConfig(device=args.device)
    if args.epochs is not None:
        cfg = replace(cfg, max_epochs=args.epochs)
    min_epochs = (args.min_epochs if args.min_epochs is not None
                  else (S3_MIN_EPOCHS if args.model in ("s3", "s4") else 0))
    cfg = replace(cfg, min_epochs=min_epochs)
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr)
    enc = EncoderConfig() if args.dropout is None else EncoderConfig(dropout=args.dropout)
    s3_config = S3Config(encoder=enc, q8_own_plan_embed=args.q8_plan_embed, q9_cv_residual=args.cv_residual,
                         own_plan_source=args.own_plan_source)
    for seed in args.seed:
        train(args.model, seed, cfg, s3_config=s3_config, out_dir=args.out, max_steps=args.max_steps,
              eval_test=not args.val_only)


if __name__ == "__main__":
    main()
