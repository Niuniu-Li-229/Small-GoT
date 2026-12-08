"""Q1-Q4 object F1 on the test split, following the official evaluation script.

    python -m smallgot.training.grounding --runs results/s3            # Q1-Q4, every seed
    python -m smallgot.training.grounding --runs results/s3 --nodes q4

Reads ``<runs>/seed*/test_predictions.jsonl`` (written by ``smallgot.training.train``) and the
test labels. Positions are rounded to 0.1 m first, as in the answer sentences the official
script reads (``smallgot.eval.sentences``).

The official script (``LLaVA/scripts/eval_v2v4real_3d_grounding.py`` in the V2V-GoT repo)
scores Q4 and Q1-Q3 in two different ways; both are reproduced here.

* **Q4** (``qa_type_id`` 14, ``evaluate_multiple_box_accuracy`` -> ``eval_multiple_center_dist_2d``,
  "to have a fair comparison to v2vllm"):
    - only samples where both the label and the answer list at least one object are scored;
    - an answer object is correct if it lies within ``threshold`` (<=) of *any* label object,
      and a label object is found if any answer object lies within ``threshold`` of it
      (no one-to-one matching);
    - P = correct answer objects / answer objects, R = found label objects / label objects,
      both summed over the scored samples.
* **Q1-Q3** (``qa_type_id`` 11-13, ``evaluate_notable_objects_prediction``):
    - every sample counts towards the totals of answer and label objects;
    - in samples with objects on both sides, objects are matched one-to-one greedily by
      distance (no distance limit), and a matched pair is correct if its distance is
      < ``threshold``;
    - P = correct pairs / answer objects, R = correct pairs / label objects.

Both print results at 0.5, 1, 2 and 4 m; 4 m is the threshold reported in the papers.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

NODES = ("q1", "q2", "q3", "q4")
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
DEFAULT_THRESHOLD = 4.0


def _objects(pos, valid) -> np.ndarray:
    """[3, 2] positions + [3] validity -> [k, 2] valid positions rounded to 0.1 m."""
    pos, valid = np.asarray(pos, dtype=float).reshape(-1, 2), np.asarray(valid, dtype=bool)
    return np.round(pos[valid], 1)


def _f1(correct_pred: float, n_pred: float, correct_gt: float, n_gt: float) -> dict[str, float]:
    p = correct_pred / n_pred if n_pred else 0.0
    r = correct_gt / n_gt if n_gt else 0.0
    return {"f1": 2 * p * r / (p + r) if p + r else 0.0, "precision": p, "recall": r}


def q4_f1(gts: list[np.ndarray], preds: list[np.ndarray], threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Official Q4 scoring (any-match, only samples with objects on both sides)."""
    correct_pred = n_pred = correct_gt = n_gt = 0
    for g, o in zip(gts, preds):
        if len(g) == 0 or len(o) == 0:
            continue
        close = np.linalg.norm(o[:, None] - g[None], axis=-1) <= threshold  # [n_out, n_gt]
        correct_pred += close.any(1).sum()
        correct_gt += close.any(0).sum()
        n_pred += len(o)
        n_gt += len(g)
    return _f1(correct_pred, n_pred, correct_gt, n_gt)


def _greedy_match(dist: np.ndarray) -> list[tuple[int, int]]:
    """One-to-one matching, smallest distance first (official ``greedy_match``, no limit)."""
    pairs, used_r, used_c = [], set(), set()
    for flat in np.argsort(dist.reshape(-1), kind="stable"):
        r, c = divmod(int(flat), dist.shape[1])
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c))
    return pairs


def notable_f1(gts: list[np.ndarray], preds: list[np.ndarray], threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Official Q1-Q3 scoring (greedy one-to-one, every sample counts)."""
    correct = n_pred = n_gt = 0
    for g, o in zip(gts, preds):
        n_gt += len(g)
        n_pred += len(o)
        if len(g) == 0 or len(o) == 0:
            continue
        dist = np.linalg.norm(g[:, None] - o[None], axis=-1)  # [n_gt, n_out]
        correct += sum(dist[r, c] < threshold for r, c in _greedy_match(dist))
    return _f1(correct, n_pred, correct, n_gt)


def node_f1(node: str, gts, preds, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    return (q4_f1 if node == "q4" else notable_f1)(gts, preds, threshold)


def load_labels(nodes=NODES, split: str = "test") -> dict[tuple, dict[str, np.ndarray]]:
    """Label objects per (scenario, t, asker). Use split="val" for tuning, never "test"."""
    from smallgot.data import SmallGoTData

    data = SmallGoTData(split)
    out = {}
    for i in range(len(data)):
        s = data[i]
        m = s["meta"]
        out[(int(m["scenario"]), int(m["t"]), m["asker"])] = {
            n: _objects(s["labels"][n]["pos"], s["labels"][n]["valid"]) for n in nodes}
    return out


def load_predictions(path: Path, nodes=NODES) -> dict[tuple, dict[str, np.ndarray]]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[(r["scenario"], r["t"], r["asker"])] = {
                n: _objects(r["answers"][n]["pos"], r["answers"][n]["valid"]) for n in nodes if n in r["answers"]}
    return out


def evaluate_file(path: Path, labels: dict, nodes=NODES, thresholds=THRESHOLDS) -> dict[str, dict[float, dict]]:
    pred = load_predictions(path, nodes)
    if set(pred) != set(labels):
        raise ValueError(f"{path}: predictions do not cover exactly the test samples")
    keys = sorted(labels)
    res = {}
    for n in nodes:
        if not all(n in pred[k] for k in keys):
            continue  # e.g. S1 has no Q1-Q4
        gts, preds = [labels[k][n] for k in keys], [pred[k][n] for k in keys]
        res[n] = {t: node_f1(n, gts, preds, t) for t in thresholds}
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="folder with seed*/test_predictions.jsonl, e.g. results/s3")
    p.add_argument("--nodes", nargs="+", default=list(NODES), choices=NODES)
    p.add_argument("--out", default=None, help="also write the results as JSON")
    args = p.parse_args(argv)
    files = sorted(Path(args.runs).glob("seed*/test_predictions.jsonl"))
    if not files:
        raise FileNotFoundError(f"no seed*/test_predictions.jsonl under {args.runs}")
    labels = load_labels(args.nodes)
    per_seed = {f.parent.name: evaluate_file(f, labels, args.nodes) for f in files}
    sd = lambda x: statistics.stdev(x) if len(x) > 1 else 0.0  # noqa: E731
    for n in args.nodes:
        rows = [r[n] for r in per_seed.values() if n in r]
        if not rows:
            continue
        print(f"{n.upper()} ({len(rows)} seeds; {'any-match, both sides non-empty' if n == 'q4' else 'greedy one-to-one'})")
        for t in THRESHOLDS:
            parts = []
            for m in ("f1", "precision", "recall"):
                v = [100 * r[t][m] for r in rows]
                parts.append(f"{m[0].upper() if m != 'f1' else 'F1'} {statistics.mean(v):5.1f} +- {sd(v):.1f}")
            print(f"  @ {t:3.1f} m: " + "  ".join(parts))
    if args.out:
        Path(args.out).write_text(json.dumps({s: {n: {str(t): v for t, v in r.items()} for n, r in res.items()}
                                              for s, res in per_seed.items()}, indent=2))


if __name__ == "__main__":
    main()
