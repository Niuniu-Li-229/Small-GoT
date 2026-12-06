import json

import pytest
import torch

from smallgot.models import EncoderConfig, HeadConfig, S3Config
from smallgot.training.train import build_model, evaluate, predict, q9_l2_sums
from tests.fakes import make_batch

SMALL = S3Config(encoder=EncoderConfig(d_model=32, num_layers=1, num_heads=4, ff_dim=64, dropout=0.0),
                 head=HeadConfig(hidden=32))


def test_q9_l2_sums_uses_1_2_3_second_waypoints():
    pred = torch.zeros(2, 6, 2)
    target = torch.zeros(2, 6, 2)
    target[:, :, 0] = torch.arange(1, 7).float()  # error i+1 metres at waypoint i
    s = q9_l2_sums(pred, target)
    assert s["q9_l2_1s"] == pytest.approx(2 * 2) and s["q9_l2_3s"] == pytest.approx(2 * 6)
    assert s["q9_l2_avg"] == pytest.approx(2 * (2 + 4 + 6) / 3)


@pytest.mark.parametrize("name", ["s1", "s3"])
def test_evaluate_and_predict_on_fake_batches(name, tmp_path):
    torch.manual_seed(0)
    model = build_model(name, SMALL)
    loader = [make_batch(seed=0), make_batch(seed=1)]
    metrics = evaluate(model, loader, torch.device("cpu"))
    assert metrics["q9_l2_avg"] > 0 and "loss" in metrics
    assert ("q8_speed_acc" in metrics) == ("q8_l1" in metrics) == (name == "s3")
    path = tmp_path / "pred.jsonl"
    assert predict(model, loader, torch.device("cpu"), path) == 6
    rec = json.loads(path.read_text().splitlines()[0])
    assert set(rec) == {"scenario", "t", "asker", "answers"}
    assert len(rec["answers"]["q9"]["traj"]) == 6
    assert ("q4" in rec["answers"]) == (name == "s3")


def test_unknown_model_name():
    with pytest.raises(ValueError):
        build_model("s9")


def test_q8_l1_is_the_paper_index_distance():
    """Paper example: output (fast, slightly left) vs truth (very slow, right) -> |0-3| + |1-4| = 6."""
    from types import SimpleNamespace

    from smallgot.training import train as train_mod

    class Fixed(torch.nn.Module):
        def forward(self, mb):
            return {"q9_traj": torch.zeros(1, 6, 2),
                    "q8_speed_logits": torch.tensor([[9.0, 0, 0, 0, 0]]),
                    "q8_steer_logits": torch.tensor([[0, 9.0, 0, 0, 0]])}

        def compute_loss(self, out, mb):
            return {"loss": torch.tensor(0.0)}

    labels = {"q9": {"traj": torch.zeros(1, 6, 2)}, "q8": {"speed": torch.tensor([3]), "steer": torch.tensor([4])}}
    mb = SimpleNamespace(labels=labels, batch_size=1)
    orig = train_mod.prepare_batch
    train_mod.prepare_batch = lambda batch, device, other_cav=True: mb
    try:
        metrics = evaluate(Fixed(), [None], torch.device("cpu"))
    finally:
        train_mod.prepare_batch = orig
    assert metrics["q8_l1"] == pytest.approx(6.0)
    assert metrics["q8_speed_acc"] == 0.0


def test_s5_graph_is_never_trained():
    from dataclasses import replace

    from smallgot.training.train import train

    with pytest.raises(ValueError, match="not trained"):
        train("s3", s3_config=replace(SMALL, graph="simplified_prediction"))


def test_min_epochs_and_validation_only_runs(tmp_path, monkeypatch):
    """Early epochs are never selected; eval_test=False never touches the test split."""
    import smallgot.training.train as train_mod
    from smallgot.training.config import TrainConfig

    splits = []

    def fake_loader(split, cfg, shuffle, seed, **kw):
        splits.append(split)
        return [make_batch(seed=0), make_batch(seed=1)]

    monkeypatch.setattr(train_mod, "make_loader", fake_loader)
    cfg = TrainConfig(max_epochs=4, min_epochs=3, early_stop_patience=1, device="cpu")
    res = train_mod.train("s1", seed=0, cfg=cfg, s3_config=SMALL, out_dir=tmp_path, eval_test=False)
    assert res["best_epoch"] >= 2 and "test" not in splits
    assert (tmp_path / "s1" / "seed0" / "val_metrics.json").exists()
    assert not (tmp_path / "s1" / "seed0" / "test_metrics.json").exists()
    lines = [json.loads(l) for l in (tmp_path / "s1" / "seed0" / "metrics.jsonl").read_text().splitlines()]
    assert len(lines) >= 3 and not any(r["best"] for r in lines[:2])
