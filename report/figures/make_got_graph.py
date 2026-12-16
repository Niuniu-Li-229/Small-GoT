"""Draw the Small-GoT reasoning graph (Fig. 1 of the report).

    /opt/anaconda3/bin/python report/figures/make_got_graph.py report/figures/got_graph.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Times New Roman"

out = sys.argv[1]
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
ax.set_xlim(-0.9, 13.65)
ax.set_ylim(-2.35, 3.55)
ax.axis("off")

BLUE, ORANGE, GREEN, GREY = "#dbe8f6", "#fde4cc", "#d9f0dc", "#eeeeee"
W, H = 1.66, 0.8
nodes = {
    "Q1": (0.6, 2.0, "Q1 visible\nnotable objects", BLUE),
    "Q2": (0.6, 0.0, "Q2 occluding\nobjects", BLUE),
    "Q3": (2.6, 0.0, "Q3 invisible\nnotable objects", BLUE),
    "Q4": (4.6, 1.0, "Q4 all notable\nobjects", BLUE),
    "Q5": (6.6, 2.0, "Q5 prediction\n(perception)", ORANGE),
    "Q6": (6.6, 0.0, "Q6 other CAV\nprediction", ORANGE),
    "Q7": (8.6, 1.0, "Q7 merged\nprediction", ORANGE),
    "Q8": (10.6, 1.0, "Q8 speed &\nsteering class", GREEN),
    "Q9": (12.6, 1.0, "Q9 planned\ntrajectory", GREEN),
}
PLAN_HEADS = {"Q1", "Q3", "Q4", "Q5", "Q7", "Q8"}

for k, (x, y, text, color) in nodes.items():
    edge = "#c0392b" if k in PLAN_HEADS else "#555555"
    lw = 2.2 if k in PLAN_HEADS else 1.0
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.04",
                                fc=color, ec=edge, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5)


def arrow(a, b, style="-|>", ls="-", color="#333333", rad=0.0):
    (x1, y1), (x2, y2) = a, b
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 lw=1.2, ls=ls, color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def right(k):
    x, y = nodes[k][:2]
    return (x + W / 2 + 0.04, y)


def left(k):
    x, y = nodes[k][:2]
    return (x - W / 2 - 0.04, y)


for a, b in [("Q2", "Q3"), ("Q1", "Q4"), ("Q3", "Q4"), ("Q4", "Q5"), ("Q4", "Q6"),
             ("Q5", "Q7"), ("Q6", "Q7"), ("Q7", "Q8"), ("Q8", "Q9")]:
    arrow(right(a), left(b))

# S5: Q5 -> Q8 bypass (dashed)
arrow((6.6 + W / 2 + 0.04, 2.15), (10.6 - 0.2, 1.0 + H / 2 + 0.04), ls="--", color="#7f7f7f", rad=-0.25)
ax.text(9.0, 2.55, "S5: skip Q6, Q7; Q8 reads Q5", fontsize=8, color="#555555", ha="center")

# S4: dashed box around Q1-Q3
ax.add_patch(FancyBboxPatch((-0.3, -0.62), 3.8, 3.25, boxstyle="round,pad=0.05",
                            fc="none", ec="#7f7f7f", ls="--", lw=1.0))
ax.text(1.6, 2.78, "S4: skip Q1-Q3; Q4 answers without context", fontsize=8, color="#555555", ha="center")

# Other CAV plan -> Q6
ax.add_patch(FancyBboxPatch((4.75, -1.42), 3.7, 0.55, boxstyle="round,pad=0.04", fc="white", ec="#555555"))
ax.text(6.6, -1.145, "other CAV's shared planned trajectory", ha="center", va="center", fontsize=8)
arrow((6.6, -0.83), (6.6, -H / 2 - 0.04))

# Shared encoder bar
ax.add_patch(FancyBboxPatch((-0.3, -2.25), 4.9, 0.6, boxstyle="round,pad=0.04", fc=GREY, ec="#555555"))
ax.text(2.15, -1.95, "Shared Transformer encoder (one pass)\ndetections of both CAVs at t-1, t + CAV states",
        ha="center", va="center", fontsize=8)
ax.text(2.15, -1.45, "scene features F go to every head", ha="center", fontsize=7.5, color="#333333")

# Legend
ax.add_patch(FancyBboxPatch((9.3, -1.95), 0.35, 0.3, boxstyle="round,pad=0.02", fc="white", ec="#c0392b", lw=2.2))
ax.text(9.8, -1.8, "head also reads the asker's own planned\ntrajectory (equal to the Q9 ground truth)",
        va="center", fontsize=7.5)
for i, (c, t) in enumerate([(BLUE, "perception"), (ORANGE, "prediction"), (GREEN, "planning")]):
    ax.add_patch(FancyBboxPatch((9.3 + i * 1.45, -1.1), 0.3, 0.25, boxstyle="round,pad=0.02", fc=c, ec="#555555"))
    ax.text(9.72 + i * 1.45, -0.975, t, va="center", fontsize=7.5)

fig.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
