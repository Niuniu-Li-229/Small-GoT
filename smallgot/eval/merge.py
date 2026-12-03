import argparse
import json
from pathlib import Path

import numpy as np

from smallgot.data import SmallGoTData
from smallgot.data.qa_parser import parse_points
from smallgot.eval.sentences import QA_TYPE_ID, sentence

OFFICIAL_STEPS = {"1s": 2, "2s": 4, "3s": 6}
POINT_STEPS = {"1s": 1, "2s": 3, "3s": 5}


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gt_answer(entry):
    return entry["conversations"][1]["value"]


def build_rows(data, predictions, node):
    index = {key: i for i, key in enumerate(data.keys)}
    qa = QA_TYPE_ID[node]
    rows, seen = [], set()
    for p in predictions:
        key = (p["t"], p["asker"])
        if key not in index:
            raise KeyError(f"prediction {key} is not in the {data.split} split")
        if key in seen:
            raise ValueError(f"duplicate prediction {key}")
        if data.scenario_of[p["t"]] != p["scenario"]:
            raise ValueError(f"prediction {key} says scenario {p['scenario']}, data says {data.scenario_of[p['t']]}")
        if node not in p["answers"]:
            raise KeyError(f"prediction {key} has no {node} answer")
        seen.add(key)
        entry = dict(data.raw_entries(index[key])[qa])
        entry["outputs"] = sentence(node, p["answers"][node], p["asker"])
        rows.append(entry)
    if len(rows) != len(data):
        raise ValueError(f"{len(rows)} predictions for {len(data)} samples")
    return rows


def build_truth_rows(data, node):
    qa = QA_TYPE_ID[node]
    rows = []
    for i in range(len(data)):
        entry = dict(data.raw_entries(i)[qa])
        entry["outputs"] = gt_answer(entry)
        rows.append(entry)
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def q9_errors(rows):
    errors = []
    for r in rows:
        out, gt = parse_points(r["outputs"]), parse_points(gt_answer(r))
        if out.shape != (6, 2) or gt.shape != (6, 2):
            raise ValueError(f"cannot read 6 waypoints: {r['outputs']!r}")
        errors.append(np.linalg.norm(out - gt, axis=1))
    return np.stack(errors)


def q9_l2(rows):
    d = q9_errors(rows)
    official = {k: float(d[:, :n].mean()) for k, n in OFFICIAL_STEPS.items()}
    point = {k: float(d[:, i].mean()) for k, i in POINT_STEPS.items()}
    official["avg"] = float(np.mean(list(official.values())))
    point["avg"] = float(np.mean(list(point.values())))
    return {"official": official, "point": point}


def format_l2(name, l2):
    o, p = l2["official"], l2["point"]
    return (f"{name}: official L2 avg {o['avg']:.3f} (1s {o['1s']:.3f}, 2s {o['2s']:.3f}, 3s {o['3s']:.3f}) | "
            f"point L2 avg {p['avg']:.3f} (1s {p['1s']:.3f}, 2s {p['2s']:.3f}, 3s {p['3s']:.3f})")


def export(rows, out_dir, node, name):
    out_dir = Path(out_dir)
    write_jsonl(rows, out_dir / f"merge_{node}.jsonl")
    if node == "q9":
        l2 = q9_l2(rows)
        (out_dir / "l2_q9.json").write_text(json.dumps(l2, indent=2))
        print(format_l2(name, l2))
    else:
        print(f"{name}: wrote {out_dir / f'merge_{node}.jsonl'}")


def run_predictions(data, pred_path, out_dir, nodes, name):
    predictions = read_predictions(pred_path)
    available = [n for n in nodes if n in predictions[0]["answers"]]
    skipped = [n for n in nodes if n not in available]
    if skipped:
        print(f"{name}: no answers for {' '.join(skipped)}, skipped")
    for node in available:
        export(build_rows(data, predictions, node), out_dir, node, name)


def main(argv=None):
    p = argparse.ArgumentParser(description="Build merge.jsonl files for the official V2V-GoT evaluation script.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred", help="one test_predictions.jsonl")
    src.add_argument("--truth", action="store_true", help="outputs = ground-truth answers (L2 must be 0)")
    src.add_argument("--results", help="folder with <model>/seed<k>/test_predictions.jsonl; also writes truth")
    p.add_argument("--out", required=True)
    p.add_argument("--nodes", nargs="+", default=["q9"], choices=sorted(QA_TYPE_ID))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = p.parse_args(argv)

    data = SmallGoTData(args.split)
    out = Path(args.out)
    if args.pred:
        run_predictions(data, args.pred, out, args.nodes, args.pred)
        return
    truth_dir = out / "truth" if args.results else out
    for node in args.nodes:
        export(build_truth_rows(data, node), truth_dir, node, "truth")
    if args.results:
        for pred in sorted(Path(args.results).rglob("test_predictions.jsonl")):
            run = pred.parent.relative_to(args.results)
            run_predictions(data, pred, out / run, args.nodes, run.as_posix())


if __name__ == "__main__":
    main()
