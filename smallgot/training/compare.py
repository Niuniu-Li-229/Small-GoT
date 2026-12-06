"""Summarize two experiments' runs and test whether B beats A on Q9 L2 (test split). Default S1 vs S3.

    python -m smallgot.training.compare --runs results            # committed results, S1 vs S3
    python -m smallgot.training.compare --runs runs --boot 2000   # local runs, faster
    python -m smallgot.training.compare --pair results/s3 runs/s5 # S3 vs S5 (names or paths)

    python -m smallgot.training.compare --runs results --l2 official   # the paper's L2 definition

Reads ``<runs>/<model>/seed*/test_metrics.json`` and ``test_predictions.jsonl`` (written by
``smallgot.training.train``). Needs the test split of the downloaded data for the ground truth.

Two definitions of the Q9 L2 at 1 / 2 / 3 s (``--l2``); "avg" is the mean of the three in both:
  * ``point`` (default, what ``train.py`` logs): the error of the single waypoint at 1, 2 or 3 s.
  * ``official`` (the official evaluation script, ``evaluate_future_trajectory``): the mean
    error over all waypoints up to 1, 2 or 3 s (the first 2, 4 or 6 waypoints). Use this one
    when comparing with the papers.

Tests (S1 - S3; numpy only):
  1. Primary: paired per-sample difference (each model averaged over its seeds) with a
     scenario-cluster bootstrap over the test scenarios -- adjacent frames are strongly
     correlated, so samples are not independent. 95% percentile CI, two-sided p-value.
     Repeated without the scenario with the largest difference (robustness).
  2. Sign test over scenarios (exact binomial).
  3. Wilcoxon signed-rank over samples (normal approximation). Assumes independent samples,
     so its p-value is far too small; reference only.
  4. Exact permutation test of the per-seed means (3 vs 3 seeds -> smallest p = 0.10).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

WAYPOINTS = [1, 3, 5]  # 1 s, 2 s, 3 s (0.5 s spacing)
L2_DEFINITIONS = ("point", "official")
SUMMARY_KEYS = ["test_q9_l2_1s", "test_q9_l2_2s", "test_q9_l2_3s", "test_q9_l2_avg",
                "test_q8_speed_acc", "test_q8_steer_acc", "test_q8_l1"]


def run_dir(runs: Path, model: str) -> Path:
    """`model` is an experiment name under `runs` (e.g. "s3") or a path to its folder of seed*/ runs."""
    p = Path(model)
    return p if p.is_dir() and any(p.glob("seed*")) else runs / model


def label(model: str) -> str:
    return Path(model).name.upper()


def summarize(runs: Path, models=("s1", "s3")) -> list[str]:
    """Mean +- std over seeds of the test metrics."""
    lines = []
    for model in models:
        files = sorted(run_dir(runs, model).glob("seed*/test_metrics.json"))
        model = label(model).lower()
        if not files:
            lines.append(f"{model.upper()}: no finished seeds")
            continue
        data = [json.loads(p.read_text()) for p in files]
        lines.append(f"{model.upper()}  seeds {[p.parent.name for p in files]}  "
                     f"best epochs {[d.get('best_epoch', '-') for d in data]}")  # '-': not trained (S5)
        for k in SUMMARY_KEYS:
            vals = [d[k] for d in data if k in d]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                lines.append(f"  {k:20s} {statistics.mean(vals):.3f} +- {sd:.3f}   "
                             f"per seed: {', '.join(f'{v:.3f}' for v in vals)}")
    return lines


def load_ground_truth() -> dict[tuple, np.ndarray]:
    from smallgot.data import SmallGoTData

    data = SmallGoTData("test")
    gt = {}
    for i in range(len(data)):
        s = data[i]
        m = s["meta"]
        gt[(int(m["scenario"]), int(m["t"]), m["asker"])] = s["labels"]["q9"]["traj"]
    return gt


def horizon_errors(err: np.ndarray, l2: str = "point") -> np.ndarray:
    """[..., 6] per-waypoint L2 -> [..., 3] L2 at 1 / 2 / 3 s under the chosen definition."""
    if l2 == "point":
        return err[..., WAYPOINTS]
    if l2 == "official":
        return np.stack([err[..., :w + 1].mean(-1) for w in WAYPOINTS], -1)
    raise ValueError(f"unknown L2 definition {l2!r} (expected one of {L2_DEFINITIONS})")


def per_sample_errors(pred_file: Path, gt: dict, keys: list, l2: str = "point", horizons: bool = False) -> np.ndarray:
    """Per-sample Q9 L2 avg [N], or [N, 3] (1 / 2 / 3 s) with ``horizons``."""
    pred = {}
    with open(pred_file) as f:
        for line in f:
            r = json.loads(line)
            pred[(r["scenario"], r["t"], r["asker"])] = np.asarray(r["answers"]["q9"]["traj"])
    if set(pred) != set(keys):
        raise ValueError(f"{pred_file}: predictions do not cover exactly the test samples")
    h = horizon_errors(np.stack([np.linalg.norm(pred[k] - gt[k], axis=-1) for k in keys]), l2)
    return h if horizons else h.mean(-1)


def cluster_bootstrap(d: np.ndarray, groups: list[np.ndarray], n_boot: int, rng) -> tuple[float, float, float]:
    """95% CI and two-sided p-value of mean(d), resampling whole groups with replacement."""
    boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        boot[b] = d[np.concatenate([groups[g] for g in pick])].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
    return float(lo), float(hi), float(p)


def wilcoxon_signed_rank(d: np.ndarray) -> tuple[float, float, int]:
    """(z, two-sided p, n) with average ranks for ties and the normal approximation."""
    d = d[d != 0]
    n = len(d)
    order = np.argsort(np.abs(d))
    absd = np.abs(d)[order]
    ranks_sorted = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks = np.empty(n)
    ranks[order] = ranks_sorted
    w_plus = ranks[d > 0].sum()
    mu, sigma = n * (n + 1) / 4, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w_plus - mu) / sigma
    return z, math.erfc(abs(z) / math.sqrt(2)), n


def _fmt_p(p: float, n_boot: int) -> str:
    return f"< {1 / n_boot:g}" if p == 0 else f"= {p:.4f}"


def compare(runs: Path, n_boot: int = 10000, seed: int = 0, a: str = "s1", b: str = "s3",
            l2: str = "point") -> list[str]:
    """Tests of A - B on the per-sample Q9 L2 avg (positive = B better). Default: S1 vs S3."""
    gt = load_ground_truth()
    keys = sorted(gt)
    scen = np.array([k[0] for k in keys])
    scenarios = sorted(set(scen.tolist()))
    groups = [np.flatnonzero(scen == s) for s in scenarios]
    A, B = label(a), label(b)
    errs = {}
    lines = []
    for model in (a, b):
        folder = run_dir(runs, model)
        files = sorted(folder.glob("seed*/test_predictions.jsonl"))
        if not files:
            raise FileNotFoundError(f"no predictions under {folder}")
        hor = np.stack([per_sample_errors(f, gt, keys, l2, horizons=True) for f in files])  # [seeds, N, 3]
        errs[model] = hor.mean(-1)  # [seeds, N]
        lines.append(f"{label(model)}: {len(files)} seeds, per-seed Q9 L2 avg = "
                     + ", ".join(f"{e.mean():.3f}" for e in errs[model]))
        if l2 != "point":  # the point definition's horizons are already in the summary above
            per_seed = hor.mean(1)  # [seeds, 3]
            sd = per_seed.std(0, ddof=1) if len(files) > 1 else np.zeros(3)
            lines.append(f"    {l2} L2 1 s / 2 s / 3 s / avg: " + " / ".join(
                f"{m:.3f} +- {e:.3f}" for m, e in zip([*per_seed.mean(0), per_seed.mean()],
                                                      [*sd, per_seed.mean(1).std(ddof=1) if len(files) > 1 else 0.0])))

    s1, s3 = errs[a].mean(0), errs[b].mean(0)  # s1 = A, s3 = B
    d = s1 - s3
    rng = np.random.default_rng(seed)
    lines += [
        "",
        f"N = {len(d)} test samples, {len(scenarios)} scenarios",
        f"Seed-averaged Q9 L2 avg: {A} {s1.mean():.3f} m, {B} {s3.mean():.3f} m; "
        f"{A} - {B} = {d.mean():.3f} m ({d.mean() / s1.mean():.1%} of {A}); {B} better on {np.mean(d > 0):.1%} of samples",
    ]

    lo, hi, p = cluster_bootstrap(d, groups, n_boot, rng)
    lines += ["", f"[1] Scenario-cluster bootstrap ({n_boot} reps): diff {d.mean():.3f} m, "
                  f"95% CI [{lo:.3f}, {hi:.3f}], two-sided p {_fmt_p(p, n_boot)}"]
    worst = max(range(len(groups)), key=lambda g: d[groups[g]].mean())
    keep = [g for i, g in enumerate(groups) if i != worst]
    idx = np.concatenate(keep)
    lo2, hi2, p2 = cluster_bootstrap(d, keep, n_boot, rng)
    lines.append(f"    without scenario {scenarios[worst]}: {A} {s1[idx].mean():.3f}, {B} {s3[idx].mean():.3f}, "
                 f"diff {d[idx].mean():.3f} m ({d[idx].mean() / s1[idx].mean():.1%}), "
                 f"95% CI [{lo2:.3f}, {hi2:.3f}], p {_fmt_p(p2, n_boot)}")

    k = sum(s1[g].mean() > s3[g].mean() for g in groups)
    m = len(groups)
    tail = sum(math.comb(m, i) for i in range(max(k, m - k), m + 1)) / 2 ** m
    lines += ["", f"[2] Sign test over scenarios: {B} better in {k}/{m}, two-sided exact p = {min(1.0, 2 * tail):.4f}"]
    for s, g in zip(scenarios, groups):
        lines.append(f"    scenario {s:2d} (n={len(g):4d}): {A} {s1[g].mean():6.3f}  {B} {s3[g].mean():6.3f}  "
                     f"diff {s1[g].mean() - s3[g].mean():+.3f}")

    z, pw, nw = wilcoxon_signed_rank(d)
    lines += ["", f"[3] Wilcoxon signed-rank over samples (reference only, samples are correlated): "
                  f"n={nw}, z={z:.2f}, p={pw:.2e}"]

    ma, mb = errs[a].mean(1), errs[b].mean(1)
    pooled = np.concatenate([ma, mb])
    obs = ma.mean() - mb.mean()
    splits = list(itertools.combinations(range(len(pooled)), len(ma)))
    diffs = [pooled[list(c)].mean() - np.delete(pooled, list(c)).mean() for c in splits]
    p_perm = float(np.mean([abs(x) >= abs(obs) - 1e-12 for x in diffs]))
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else 0.0  # noqa: E731
    lines += ["", f"[4] Seed-level exact permutation ({len(splits)} splits): {A} {ma.mean():.3f} +- {sd(ma):.3f}, "
                  f"{B} {mb.mean():.3f} +- {sd(mb):.3f}, two-sided p = {p_perm:.3f} "
                  f"(smallest possible p = {2 / len(splits):.3f})"]
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results", help="directory with one folder of seed*/ runs per experiment")
    p.add_argument("--pair", nargs=2, default=["s1", "s3"], metavar=("A", "B"),
                   help="experiments to compare, as names under --runs or paths (default: s1 s3)")
    p.add_argument("--boot", type=int, default=10000, help="bootstrap repetitions")
    p.add_argument("--l2", default="point", choices=L2_DEFINITIONS,
                   help="Q9 L2 definition: point (train.py) or official (the papers' evaluation script)")
    p.add_argument("--out", default=None, help="also write the report to this file")
    args = p.parse_args(argv)
    runs = Path(args.runs)
    a, b = args.pair
    lines = ["== Test metrics (mean +- std over seeds) ==", *summarize(runs, (a, b)), "",
             f"== {label(a)} vs {label(b)} statistical tests (Q9 L2 avg, test split) ==",
             *compare(runs, args.boot, a=a, b=b, l2=args.l2)]
    if args.l2 != "point":
        lines[0] = "== Test metrics (mean +- std over seeds; test_metrics.json uses the point L2 definition) =="
        lines.insert(lines.index(f"== {label(a)} vs {label(b)} statistical tests (Q9 L2 avg, test split) =="),
                     f"L2 definition used below: {args.l2}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
