import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smallgot.eval.sentences import QA_TYPE_ID

ROOT = Path(__file__).resolve().parents[2]
DMSTRACK = ROOT / "Data/DMSTrack"
LLAVA = ROOT / "Data/LLaVA"
SCRIPT = "scripts/eval_v2v4real_3d_grounding.py"
NPY = DMSTRACK / "V2V4Real/official_models/no_fusion_keep_all/npy"
WAYPOINTS = {"q1": 0, "q2": 0, "q3": 0, "q4": 0, "q5": 1, "q6": 1, "q7": 1, "q8": 6, "q9": 6}
METRIC = re.compile(r"^([^:]+?)\s*:\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
NOT_METRICS = ("data", "gt_", "output_boxes", "args.", "num_future_waypoints")


def environment():
    env = dict(os.environ)
    paths = [DMSTRACK / "AB3DMOT", DMSTRACK / "AB3DMOT/Xinshuo_PyToolbox", DMSTRACK / "V2V4Real",
             DMSTRACK / "DMSTrack", DMSTRACK]
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in paths)
    env["NUMBA_DISABLE_JIT"] = "1"
    return env


def command(merge_file, node):
    return [sys.executable, SCRIPT, "--simplified", "--multiple-output", "--max-num-answer-objects", "3",
            "--qa-type-id", str(QA_TYPE_ID[node]), "--num-future-waypoints", str(WAYPOINTS[node]),
            "--npy-save-path", str(NPY), "--answers-file", str(Path(merge_file).resolve())]


def parse_metrics(text):
    metrics = {}
    for line in text.splitlines():
        m = METRIC.match(line.strip())
        if not m or m.group(1).startswith(NOT_METRICS):
            continue
        key, n = m.group(1).strip(), 2
        name = key
        while name in metrics:
            name, n = f"{key} #{n}", n + 1
        metrics[name] = float(m.group(2))
    return metrics


def find_jobs(eval_dir, nodes):
    jobs = []
    for merge_file in sorted(Path(eval_dir).rglob("merge_q*.jsonl")):
        node = merge_file.stem.split("_")[1]
        if node in nodes:
            jobs.append((merge_file.parent.relative_to(eval_dir).as_posix(), node, merge_file))
    return jobs


def run_one(job, out_dir, skip_existing):
    run, node, merge_file = job
    out = Path(out_dir) / run
    txt, js = out / f"{node}.txt", out / f"{node}.json"
    if skip_existing and js.exists():
        return run, node, json.loads(js.read_text()), "skipped"
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(command(merge_file, node), cwd=LLAVA, env=environment(),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"{run} {node} failed, see {txt}")
    metrics = parse_metrics(proc.stdout)
    js.write_text(json.dumps(metrics, indent=2))
    return run, node, metrics, "done"


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the official V2V-GoT evaluation script on merge files.")
    p.add_argument("--eval-dir", default="runs/eval")
    p.add_argument("--out", default="runs/official")
    p.add_argument("--nodes", nargs="+", default=sorted(QA_TYPE_ID), choices=sorted(QA_TYPE_ID))
    p.add_argument("--runs", nargs="+", default=None, help="only these run folders, e.g. s3/seed0 truth")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args(argv)

    jobs = find_jobs(args.eval_dir, set(args.nodes))
    if args.runs:
        jobs = [j for j in jobs if j[0] in args.runs]
    print(f"{len(jobs)} evaluations", flush=True)
    summary = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for run, node, metrics, status in pool.map(lambda j: run_one(j, args.out, args.skip_existing), jobs):
            summary.setdefault(run, {})[node] = metrics
            print(f"{status}: {run} {node} ({len(metrics)} metrics)", flush=True)
    path = Path(args.out) / "summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for run, nodes in summary.items():
        old.setdefault(run, {}).update(nodes)
    path.write_text(json.dumps(old, indent=2, sort_keys=True))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
