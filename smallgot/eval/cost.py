import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

FLOAT_BYTES = 4
BOX_VALUES = 8
PLAN_VALUES = 12
STATE_VALUES = 3
OUTLIER_FACTOR = 5
PAPER_COMM_MB = 0.4068


def parameter_count(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())["parameters"]


def training_time(metrics_path, outlier_factor=OUTLIER_FACTOR):
    times = [json.loads(line)["time_s"] for line in open(metrics_path) if line.strip()]
    median = statistics.median(times)
    outliers = [i for i, t in enumerate(times) if t > outlier_factor * median]
    cleaned = [median if i in outliers else t for i, t in enumerate(times)]
    return {"epochs": len(times), "raw_s": sum(times), "cleaned_s": sum(cleaned),
            "median_epoch_s": median, "outlier_epochs": outliers}


def message_bytes(num_boxes, frames=1):
    return FLOAT_BYTES * (frames * num_boxes * BOX_VALUES + PLAN_VALUES + STATE_VALUES)


def communication(npy_dir, keys):
    sender = {"ego": "1", "1": "ego"}
    counts = []
    for t, asker in keys:
        boxes = np.load(Path(npy_dir) / sender[asker] / f"{t:04d}_pred.npy", mmap_mode="r")
        counts.append(boxes.shape[0])
    counts = np.array(counts)
    per_frame = message_bytes(counts, 1)
    with_prev = message_bytes(counts, 2)
    return {"samples": len(counts), "boxes_mean": float(counts.mean()), "boxes_max": int(counts.max()),
            "bytes_per_frame_mean": float(per_frame.mean()), "bytes_per_frame_max": int(per_frame.max()),
            "bytes_two_frames_mean": float(with_prev.mean()), "paper_mb": PAPER_COMM_MB}


GRAPH = {"s3": "full", "s4": "simplified_perception", "s5": "simplified_prediction"}
SOURCE = {"s1": "s1", "s3": "s3", "s4": "s4", "s5": "s3"}


def load_model(name, run_dir):
    import torch
    from smallgot.models import EncoderConfig, HeadConfig
    from smallgot.models.config import S1Config
    from smallgot.models.direct_planner import DirectPlanner
    from smallgot.training.s5 import load_s3
    if name == "s1":
        d = dict(json.loads((Path(run_dir) / "config.json").read_text())["model_config"])
        config = S1Config(encoder=EncoderConfig(**d.pop("encoder")), q9_head=HeadConfig(**d.pop("q9_head")), **d)
        model = DirectPlanner(config)
        model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    else:
        model = load_s3(Path(run_dir), GRAPH[name], "cpu")
    return model.eval()


def collate_batches(batch_size):
    from torch.utils.data import DataLoader
    from smallgot.data.torch_dataset import TorchSmallGoT
    return list(DataLoader(TorchSmallGoT("test"), batch_size=batch_size, shuffle=False, num_workers=0))


def time_inference(model, batches, repeats=3):
    import torch
    from smallgot.models import prepare_batch
    with torch.no_grad():
        for batch in batches[:3]:
            model.to_answers(model(prepare_batch(batch, "cpu")), prepare_batch(batch, "cpu"))
        passes = []
        for _ in range(repeats):
            n, start = 0, time.perf_counter()
            for batch in batches:
                mb = prepare_batch(batch, "cpu")
                model.to_answers(model(mb), mb)
                n += mb.batch_size
            passes.append((time.perf_counter() - start) / n)
    return {"ms_per_sample": 1000 * statistics.median(passes), "samples": n, "repeats": repeats}


def main(argv=None):
    p = argparse.ArgumentParser(description="Cost measurements for hypothesis 2.")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="runs/cost/cost.json")
    p.add_argument("--skip-inference", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)

    results = Path(args.results)
    report = {"parameters": {}, "training": {}, "inference": {}, "communication": {}}
    for run in sorted(results.glob("s[134]/seed*")):
        name = run.as_posix().split("/")[-2] + "/" + run.name
        report["parameters"][name] = parameter_count(run)
        report["training"][name] = training_time(run / "metrics.jsonl")
        report["training"][name]["device"] = json.loads((run / "config.json").read_text())["device"]
        print(name, report["parameters"][name], report["training"][name], flush=True)

    from smallgot.data import SmallGoTData
    data = SmallGoTData("test")
    report["communication"] = communication(data.npy, data.keys)
    print("communication", report["communication"], flush=True)

    if not args.skip_inference:
        import torch
        report["inference"]["machine"] = {"cpu": platform.processor(), "torch": torch.__version__,
                                          "threads": torch.get_num_threads()}
        for batch_size in (1, 64):
            batches = collate_batches(batch_size)
            for name in ("s1", "s3", "s4", "s5"):
                for seed in range(3):
                    key = f"{name}/seed{seed}/batch{batch_size}"
                    model = load_model(name, results / SOURCE[name] / f"seed{seed}")
                    report["inference"][key] = time_inference(model, batches, args.repeats)
                    print(key, report["inference"][key], flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
