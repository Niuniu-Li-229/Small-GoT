"""S5: test the trained S3 models on the simplified prediction graph (V2V-GoT Fig. 4c). No training.

    python -m smallgot.training.s5                                   # S3 runs in results/s3, seeds 0 1 2
    python -m smallgot.training.s5 --graph full --out runs/s3_check  # sanity check: reproduces S3
    python -m smallgot.training.s5 --s3-runs runs/s4 --graph full --out runs/s4_full   # S4 model, full graph

The last line tests the trained S4 models (``--model s4`` in ``smallgot.training.train``) on the
full graph, to check that the extra "Q4 without context" training did not change the rest of
the model.

As in the paper (Sec. V-C-2) and the team plan, S5 uses the same S3 weights and only changes the
inference graph: Q6 and Q7 are skipped and Q8 reads Q5's answer. Each S3 seed is tested
separately, on the same test split and with the same metrics as ``smallgot.training.train``.

Outputs in ``<out>/seed<k>/`` (same files as a training run, so ``compare`` reads them):
    config.json             model config (graph = simplified_prediction) and the source checkpoint
    test_metrics.json       Q9 L2 at 1/2/3 s and average, Q8 accuracy and L1, node losses
    test_predictions.jsonl  one line per test sample (no q6 / q7: the graph skips them)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from smallgot.models import EncoderConfig, HeadConfig, S3Config, SmallGoT, count_parameters
from smallgot.training.config import TrainConfig, resolve_device
from smallgot.training.train import evaluate, make_loader, predict


def s3_config_from_dict(d: dict[str, Any]) -> S3Config:
    """Rebuild an S3Config from the "model_config" block of a run's config.json."""
    d = dict(d)
    return S3Config(encoder=EncoderConfig(**d.pop("encoder")), head=HeadConfig(**d.pop("head")), **d)


def load_s3(run: Path, graph: str = "simplified_prediction", device: torch.device | str = "cpu") -> SmallGoT:
    """S3 (or S4) model of one run folder (config.json + best.pt), set to the given reasoning graph."""
    cfg = json.loads((run / "config.json").read_text())
    if cfg["model"] not in ("s3", "s4"):
        raise ValueError(f"{run} is a {cfg['model']!r} run, expected 's3' or 's4'")
    model = SmallGoT(replace(s3_config_from_dict(cfg["model_config"]), graph=graph))
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))  # strict: same modules
    return model.to(device).eval()


def run_s5(
    s3_runs: str | Path = "results/s3",
    seeds: tuple[int, ...] = (0, 1, 2),
    out_dir: str | Path = "runs/s5",
    graph: str = "simplified_prediction",
    device: str = "auto",
) -> dict[int, dict[str, float]]:
    """Test every S3 seed on `graph`. Returns {seed: test metrics}."""
    dev = resolve_device(device)
    cfg = TrainConfig(device=device)
    results = {}
    for seed in seeds:
        src = Path(s3_runs) / f"seed{seed}"
        model = load_s3(src, graph, dev)
        trained = json.loads((src / "config.json").read_text())["model"]
        dst = Path(out_dir) / f"seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text(json.dumps({
            "model": "s5" if graph == "simplified_prediction" else trained, "seed": seed,
            "source_checkpoint": str(src / "best.pt"), "parameters": count_parameters(model),
            "device": str(dev), "model_config": asdict(model.config),
        }, indent=2, default=str))
        loader = make_loader("test", cfg, False, seed)
        test = evaluate(model, loader, dev)
        predict(model, loader, dev, dst / "test_predictions.jsonl")
        result = {f"test_{k}": v for k, v in test.items()}
        (dst / "test_metrics.json").write_text(json.dumps(result, indent=2))
        results[seed] = result
        print(f"[{graph} seed{seed}] test Q9 L2 avg {test['q9_l2_avg']:.3f} (1s {test['q9_l2_1s']:.3f}, "
              f"2s {test['q9_l2_2s']:.3f}, 3s {test['q9_l2_3s']:.3f}); Q8 L1 {test['q8_l1']:.4f}, "
              f"speed acc {test['q8_speed_acc']:.3f}, steer acc {test['q8_steer_acc']:.3f}", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--s3-runs", default="results/s3", help="folder with the S3 (or S4) seed<k>/ runs")
    p.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="runs/s5")
    p.add_argument("--graph", default="simplified_prediction", choices=["simplified_prediction", "full"],
                   help="'full' re-tests S3 unchanged (sanity check)")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    run_s5(args.s3_runs, tuple(args.seed), args.out, args.graph, args.device)


if __name__ == "__main__":
    main()
