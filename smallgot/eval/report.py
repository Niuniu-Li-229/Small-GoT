import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

Q4_F1 = {"0.5": "f1 #2", "1": "f1 #3", "2": "f1 #4", "4": "f1 #5"}

TABLES = [
    ("Q9 L2 (m, original-paper definition)", [
        ("1 s", "q9", "l2_error_avg_1s", 1), ("2 s", "q9", "l2_error_avg_2s", 1),
        ("3 s", "q9", "l2_error_avg_3s", 1), ("avg", "q9", "l2_error_avg_all", 1)]),
    ("Q9 collision rate (%)", [
        ("1 s", "q9", "collision_rate_1s", 100), ("2 s", "q9", "collision_rate_2s", 100),
        ("3 s", "q9", "collision_rate_3s", 100), ("avg", "q9", "collision_rate_avg_all", 100)]),
    ("Q8", [
        ("speed acc (%)", "q8", "speed_accuracy", 100), ("steer acc (%)", "q8", "steering_accuracy", 100),
        ("L1", "q8", "action_edit_dist", 1)]),
    ("Q1-Q7", [
        ("Q1 F1@4m (%)", "q1", "localization_f1 @ 4.000000", 100),
        ("Q2 F1@4m (%)", "q2", "localization_f1 @ 4.000000", 100),
        ("Q3 F1@4m (%)", "q3", "localization_f1 @ 4.000000", 100),
        ("Q4 F1@4m (%)", "q4", Q4_F1["4"], 100),
        ("Q5 L2 3 s (m)", "q5", "l2_error_avg_3s", 1),
        ("Q6 acc (%)", "q6", "binary classification accuracy", 100),
        ("Q7 L2 3 s (m)", "q7", "l2_error_avg_3s", 1)]),
]


def group_runs(summary):
    groups = defaultdict(list)
    for run, nodes in summary.items():
        groups[run.split("/")[0]].append(nodes)
    return groups


def cell(values):
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}"


def collect(runs, node, key, scale):
    return [r[node][key] * scale for r in runs if node in r and key in r[node]]


def render(summary, models):
    groups = group_runs(summary)
    lines = []
    for title, columns in TABLES:
        rows = [(m, [collect(groups[m], n, k, s) for _, n, k, s in columns]) for m in models if m in groups]
        rows = [(m, vals) for m, vals in rows if any(vals)]
        if not rows:
            continue
        lines += [f"### {title}", "", "| model | " + " | ".join(c[0] for c in columns) + " |",
                  "|---" * (len(columns) + 1) + "|"]
        for m, vals in rows:
            seeds = max(len(v) for v in vals)
            lines.append(f"| {m.upper()} (n={seeds}) | " + " | ".join(cell(v) for v in vals) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Tables (mean ± std over seeds) from official-eval summary.json.")
    p.add_argument("--summary", default="runs/official/summary.json")
    p.add_argument("--models", nargs="+", default=["truth", "s0", "s1", "s3", "s4", "s5"])
    p.add_argument("--out", default="runs/official/results.md")
    args = p.parse_args(argv)
    text = render(json.loads(Path(args.summary).read_text()), args.models)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
