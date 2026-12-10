import argparse
import json
from pathlib import Path

import numpy as np

from smallgot.eval.report import Q4_F1, collect, group_runs

OURS = "#257de0"
PAPER = "#f47230"
BASELINE = "#8c8c8c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

PAPER_L2 = {"s1": 4.93, "s3": 2.62, "s4": 2.84, "s5": 3.24}
PAPER_CR = {"s1": 2.85, "s3": 1.83, "s4": 1.89, "s5": 2.17}
PAPER_NODES = {"q1": 52.5, "q2": 30.1, "q3": 44.0, "q4": 60.8, "q6": 87.4}
GRAPHS = [("s1", "Direct planner\nS1 · V2V-LLM"), ("s3", "Full GoT\nS3 · V2V-GoT"),
          ("s4", "Simplified\nperception · S4"), ("s5", "Simplified\nprediction · S5")]
NODES = [("q1", "Q1\nvisible", "localization_f1 @ 4.000000"), ("q2", "Q2\noccluding", "localization_f1 @ 4.000000"),
         ("q3", "Q3\ninvisible", "localization_f1 @ 4.000000"), ("q4", "Q4\noverall", Q4_F1["4"]),
         ("q6", "Q6\nplan-aware", "binary classification accuracy")]
FOOT = "Ours: mean ± std over 3 seeds. Paper: V2V-GoT Tables I–II, single run."


def style(plt):
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": TEXT,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def rounded_bar(ax, x, height, width, color, radius_px=4):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    if height <= 0:
        return
    ax.figure.canvas.draw()
    to_px = ax.transData.transform
    (x0, y0), (x1, y1) = to_px((0, 0)), to_px((1, 1))
    px_x, px_y = abs(x1 - x0), abs(y1 - y0)
    r_x = min(radius_px / px_x, width / 2)
    r_y = radius_px / px_y
    if height <= 2 * r_y:
        ax.add_patch(Rectangle((x - width / 2, 0), width, height, facecolor=color, edgecolor="none", zorder=2))
        return
    ax.add_patch(FancyBboxPatch((x - width / 2 + r_x, r_y), width - 2 * r_x, height - 2 * r_y,
                                boxstyle=f"round,pad={r_x},rounding_size={r_x}", mutation_aspect=r_y / r_x,
                                facecolor=color, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((x - width / 2, 0), width, height - r_y, facecolor=color, edgecolor="none", zorder=2))


def stats(groups, model, node, key, scale):
    v = collect(groups[model], node, key, scale)
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def paired_columns(plt, labels, ours, ours_sd, paper, title, ylabel, ymax, fmt, out, paper_label, baseline=None, ticks=None):
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(labels))
    w = 0.3
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, ymax)
    for i in range(len(labels)):
        rounded_bar(ax, x[i] - w / 2 - 0.01, ours[i], w, OURS)
        if paper[i] is not None:
            rounded_bar(ax, x[i] + w / 2 + 0.01, paper[i], w, PAPER)
    ax.errorbar(x - w / 2 - 0.01, ours, yerr=ours_sd, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
    pad = ymax * 0.015
    for i in range(len(labels)):
        ax.text(x[i] - w / 2 - 0.01, ours[i] + ours_sd[i] + pad, fmt.format(ours[i]), ha="center", va="bottom", fontsize=9, color=TEXT)
        if paper[i] is not None:
            ax.text(x[i] + w / 2 + 0.01, paper[i] + pad, fmt.format(paper[i]), ha="center", va="bottom", fontsize=9, color=TEXT_2)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=OURS, label="Small-GoT (ours, ~0.86 M params)"), Patch(color=PAPER, label=paper_label)]
    if baseline is not None:
        value, name = baseline
        ax.axhline(value, color=BASELINE, linewidth=1.2, zorder=1)
        handles.append(Line2D([], [], color=BASELINE, linewidth=1.2, label=f"{name} ({fmt.format(value)})"))
    if ticks is not None:
        ax.set_yticks(ticks)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold", pad=26)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), fontsize=9,
              handlelength=1.2, columnspacing=1.4, borderaxespad=0.2)
    fig.text(0.01, -0.02, FOOT, fontsize=8, color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


def seed_dots(plt, groups, out):
    from matplotlib.lines import Line2D
    models = [("s1", "S1 direct planner"), ("s3", "S3 full GoT"), ("s4", "S4 simplified perception"),
              ("s5", "S5 simplified prediction")]
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    s0 = collect(groups["s0"], "q9", "collision_rate_3s", 100)[0]
    ax.axvline(s0, color=BASELINE, linewidth=1.2, zorder=0)
    ax.axvline(3.45, color=PAPER, linewidth=1.2, zorder=0)
    names = []
    for i, (m, name) in enumerate(models):
        v = collect(groups[m], "q9", "collision_rate_3s", 100)
        y = len(models) - 1 - i
        ax.plot([min(v), max(v)], [y, y], color=GRID, linewidth=4, zorder=1, solid_capstyle="round")
        ax.scatter(v, [y] * len(v), s=64, color=OURS, edgecolor="white", linewidth=2, zorder=3)
        names.append(f"{name}\n" + " / ".join(f"{a:.2f}" for a in v) + " %")
    ax.set_yticks(range(len(models)), list(reversed(names)))
    ax.set_xticks(range(0, 18, 2))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(-0.5, len(models) - 0.5)
    ax.set_xlabel("collision rate at 3 s (%)")
    ax.set_title("Collision rate at 3 s for each training seed (%, lower is better)", loc="left", fontsize=12,
                 fontweight="semibold", pad=26)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="none", markersize=8, markerfacecolor=OURS,
                              markeredgecolor="white", label="one seed (0, 1, 2)"),
                       Line2D([], [], color=BASELINE, linewidth=1.2, label=f"S0 constant velocity ({s0:.2f})"),
                       Line2D([], [], color=PAPER, linewidth=1.2, label="Paper V2V-GoT (3.45)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9, borderaxespad=0.2)
    fig.text(0.01, -0.04, "Seed values listed in order 0 / 1 / 2. S5 uses S3's weights, so its seeds match S3.",
             fontsize=8, color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Figures for the official evaluation results.")
    p.add_argument("--summary", default="runs/official/summary.json")
    p.add_argument("--out", default="docs/figures")
    args = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    groups = group_runs(json.loads(Path(args.summary).read_text()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s0_l2 = collect(groups["s0"], "q9", "l2_error_avg_all", 1)[0]
    s0_cr = collect(groups["s0"], "q9", "collision_rate_avg_all", 100)[0]
    labels = [n for _, n in GRAPHS]
    l2 = [stats(groups, m, "q9", "l2_error_avg_all", 1) for m, _ in GRAPHS]
    paired_columns(plt, labels, [a for a, _ in l2], [b for _, b in l2], [PAPER_L2[m] for m, _ in GRAPHS],
                   "Q9 planning error, average L2 (m, lower is better)", "L2 (m)", 6, "{:.2f}",
                   out / "q9_l2.png", "Paper (V2V-LLM / V2V-GoT, 7 B)", baseline=(s0_l2, "S0 constant velocity"))
    cr = [stats(groups, m, "q9", "collision_rate_avg_all", 100) for m, _ in GRAPHS]
    paired_columns(plt, labels, [a for a, _ in cr], [b for _, b in cr], [PAPER_CR[m] for m, _ in GRAPHS],
                   "Q9 collision rate, average over 1–3 s (%, lower is better)", "collision rate (%)", 8, "{:.2f}",
                   out / "q9_collision.png", "Paper (V2V-LLM / V2V-GoT, 7 B)", baseline=(s0_cr, "S0 constant velocity"))
    nodes = [stats(groups, "s3", n, k, 100) for n, _, k in NODES]
    paired_columns(plt, [l for _, l, _ in NODES], [a for a, _ in nodes], [b for _, b in nodes],
                   [PAPER_NODES[n] for n, _, _ in NODES],
                   "Intermediate nodes: S3 vs paper V2V-GoT (%, higher is better)", "F1 at 4 m / accuracy (%)", 104, "{:.1f}",
                   out / "nodes.png", "Paper V2V-GoT (7 B)", ticks=range(0, 101, 20))
    seed_dots(plt, groups, out / "collision_seeds.png")
    for f in sorted(out.glob("*.png")):
        print(f)


if __name__ == "__main__":
    main()
