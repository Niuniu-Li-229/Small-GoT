"""Draw Figures 2-4 of the final report (run from the repository root).

    /opt/anaconda3/bin/python report/figures/make_figures.py

Sources:
  * Official Q9 L2 / collision rate of S0-S5: docs/evaluation.md Section 7 (official V2V-GoT script).
  * Paper numbers: V2V-GoT [1], Tables I and II (single runs).
  * Supplementary training runs (own plan replaced by constant velocity; constant-velocity residual):
    docs/model_results.md and report/report_result.md (Leijie, runs/final2, runs/final3).
  * Test-time interventions: results/s3_diagnostics.json (smallgot.training.diagnostics).
  * Occluded / non-occluded L2: results/q9_l2_by_group.json (smallgot.eval.groups).
  * Per-node metrics: docs/evaluation.md Section 7.4.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
OURS, PAPER, GREY, RED = "#2f6db5", "#e08a3c", "#7f7f7f", "#c0392b"


def label_bars(ax, bars, values, fmt="{:.2f}", dy=0.02, err=None):
    top = ax.get_ylim()[1]
    err = err or [0] * len(values)
    for b, v, e in zip(bars, values, err):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (e or 0) + dy * top, fmt.format(v),
                ha="center", va="bottom", fontsize=7.5)


# ---------------------------------------------------------------- Figure 2: main results
def figure2():
    groups = ["Direct planner\nS1 / V2V-LLM", "Full GoT\nS3 / V2V-GoT",
              "Simplified\nperception (S4)", "Simplified\nprediction (S5)"]
    l2, l2_sd, l2_paper = [4.62, 1.66, 1.67, 1.66], [0.50, 0.08, 0.10, 0.08], [4.93, 2.62, 2.84, 3.24]
    col, col_sd, col_paper = [5.68, 0.14, 0.70, 0.14], [1.33, 0.11, 0.47, 0.11], [2.85, 1.83, 1.89, 2.17]
    s0 = {"l2": 1.25, "col": 0.65}
    x, w = np.arange(4), 0.36
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45), dpi=300)
    for ax, (ours, sd, paper, key, title, ylim) in zip(axes, [
            (l2, l2_sd, l2_paper, "l2", "(a) Q9 L2 error, average of 1-3 s (m)", 6.3),
            (col, col_sd, col_paper, "col", "(b) Q9 collision rate, average of 1-3 s (%)", 7.6)]):
        ax.set_ylim(0, ylim)
        b1 = ax.bar(x - w / 2, ours, w, yerr=sd, capsize=2, color=OURS, label="ours (0.86 M params, 3 seeds)",
                    error_kw={"lw": 0.8})
        b2 = ax.bar(x + w / 2, paper, w, color=PAPER, label="paper (7 B LLM, single run)")
        ax.axhline(s0[key], color=GREY, ls="--", lw=1, label=f"S0 constant velocity ({s0[key]})")
        label_bars(ax, b1, ours, err=sd)
        label_bars(ax, b2, paper)
        ax.set_xticks(x, groups, fontsize=7.5)
        ax.set_title(title, loc="left")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_main_results.png", bbox_inches="tight", facecolor="white")


# ---------------------------------------------------------------- Figure 3: where the gain comes from
def figure3():
    diag = json.loads((ROOT / "results/s3_diagnostics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55), dpi=300, gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    names = ["S1", "S3 without\ntrue plan", "S3"]
    full = [4.62, 2.47, 1.66]
    resid = [1.31, 1.29, 1.20]
    x, w = np.arange(3), 0.36
    b1 = ax.bar(x - w / 2, full, w, color=OURS, label="predicts the full trajectory")
    b2 = ax.bar(x + w / 2, resid, w, color="#9ec0e6", label="predicts a correction to S0")
    ax.axhline(1.25, color=GREY, ls="--", lw=1, label="S0 constant velocity (1.25)")
    ax.set_ylim(0, 5.6)
    label_bars(ax, b1, full)
    label_bars(ax, b2, resid)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylabel("Q9 L2 avg (m)")
    ax.set_title("(a) Retrained variants", loc="left")
    ax.legend(fontsize=7.2, loc="upper right")

    ax = axes[1]
    rows = [("none", "No change (S3 as trained)"), ("q8_true", "Q9 gets the true Q8 class"),
            ("no_asker_prev_pose", "Encoder misses the car's\nprevious pose"),
            ("q7_answer_empty", "Q8 gets an empty Q7 answer"),
            ("own_plan_cv", "Plan replaced by constant\nvelocity at test time"),
            ("q8_other_sample", "Q9 gets another sample's\nQ8 class")]
    vals = [diag[k]["q9_l2_mean"] for k, _ in rows]
    sds = [diag[k]["q9_l2_std"] for k, _ in rows]
    colors = [OURS if k != "q8_other_sample" else RED for k, _ in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, xerr=sds, color=colors, height=0.6, capsize=2, error_kw={"lw": 0.8})
    for yi, v in zip(y, vals):
        ax.text(v + 0.12, yi, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y, [r for _, r in rows], fontsize=7.5)
    ax.set_xlim(0, 3.7)
    ax.set_xlabel("Q9 L2 avg (m)")
    ax.set_title("(b) Test-time interventions on trained S3", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_gain_sources.png", bbox_inches="tight", facecolor="white")


# ---------------------------------------------------------------- Figure 4: occlusion and nodes
def figure4():
    groups = json.loads((ROOT / "results/q9_l2_by_group.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35), dpi=300, gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    models = ["S0", "S1", "S3", "S4", "S5"]
    occ = [groups["models"][m]["occluded"]["mean"] for m in models]
    occ_sd = [groups["models"][m]["occluded"]["std"] or None for m in models]
    non = [groups["models"][m]["non_occluded"]["mean"] for m in models]
    non_sd = [groups["models"][m]["non_occluded"]["std"] or None for m in models]
    x, w = np.arange(len(models)), 0.36
    ax.set_ylim(0, 7.8)
    b1 = ax.bar(x - w / 2, occ, w, yerr=[e or 0 for e in occ_sd], capsize=2, color="#7a4fa3", error_kw={"lw": 0.8},
                label=f"occluded (n = {groups['n_occluded']})")
    b2 = ax.bar(x + w / 2, non, w, yerr=[e or 0 for e in non_sd], capsize=2, color="#c9b3df", error_kw={"lw": 0.8},
                label=f"non-occluded (n = {groups['n_non_occluded']:,})")
    label_bars(ax, b1, occ, err=occ_sd)
    label_bars(ax, b2, non, err=non_sd)
    ax.set_xticks(x, models)
    ax.set_ylabel("Q9 L2 avg (m)")
    ax.set_title("(a) Occluded vs non-occluded test samples", loc="left")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1]
    nodes = ["Q1 F1", "Q2 F1", "Q3 F1", "Q4 F1", "Q6 acc."]
    ours = [74.7, 60.6, 19.0, 81.4, 90.8]
    ours_sd = [0.7, 2.4, 3.1, 3.9, 1.6]
    paper = [52.5, 30.1, 44.0, 60.8, 87.4]
    x = np.arange(len(nodes))
    ax.set_ylim(0, 112)
    b1 = ax.bar(x - w / 2, ours, w, yerr=ours_sd, capsize=2, color=OURS, label="S3 (ours)", error_kw={"lw": 0.8})
    b2 = ax.bar(x + w / 2, paper, w, color=PAPER, label="V2V-GoT (paper)")
    label_bars(ax, b1, ours, "{:.0f}", err=ours_sd)
    label_bars(ax, b2, paper, "{:.0f}")
    ax.set_xticks(x, nodes, fontsize=8)
    ax.set_ylabel("%")
    ax.set_title("(b) Intermediate nodes (higher is better)", loc="left")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_occlusion_nodes.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    figure2()
    figure3()
    figure4()
    print("wrote", sorted(p.name for p in OUT.glob("fig*.png")))
