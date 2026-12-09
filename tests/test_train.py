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


@pytest.mark.parametrize("name", ["s1", "s3", "s4"])
def test_evaluate_and_predict_on_fake_batches(name, tmp_path):
    torch.manual_seed(0)
    model = build_model(name, SMALL)
    loader = [make_batch(seed=0), make_batch(seed=1)]
    metrics = evaluate(model, loader, torch.device("cpu"))
    assert metrics["q9_l2_avg"] > 0 and "loss" in metrics
    assert ("q8_speed_acc" in metrics) == ("q8_l1" in metrics) == (name != "s1")
    assert ("loss_q1" in metrics) == (name == "s3")  # S4 skips Q1-Q3 at test time
    path = tmp_path / "pred.jsonl"
    assert predict(model, loader, torch.device("cpu"), path) == 6
    rec = json.loads(path.read_text().splitlines()[0])
    assert set(rec) == {"scenario", "t", "asker", "answers"}
    assert len(rec["answers"]["q9"]["traj"]) == 6
    assert ("q4" in rec["answers"]) == (name != "s1")
    assert ("q1" in rec["answers"]) == (name == "s3")


def test_s4_is_s3_on_the_simplified_perception_graph():
    s3, s4 = build_model("s3", SMALL), build_model("s4", SMALL)
    assert s3.config.graph == "full" and s4.config.graph == "simplified_perception"
    assert s3.state_dict().keys() == s4.state_dict().keys()


def test_s4_training_run_uses_the_s4_graph(tmp_path, monkeypatch):
    """Training adds the no-context Q4 loss; validation and test run Fig. 4b (no Q1-Q3)."""
    import smallgot.training.train as train_mod
    from smallgot.training.config import TrainConfig

    monkeypatch.setattr(train_mod, "make_loader", lambda *a, **k: [make_batch(seed=0), make_batch(seed=1)])
    cfg = TrainConfig(max_epochs=2, device="cpu")
    res = train_mod.train("s4", seed=0, cfg=cfg, s3_config=SMALL, out_dir=tmp_path)
    run = tmp_path / "s4" / "seed0"
    assert json.loads((run / "config.json").read_text())["model_config"]["graph"] == "simplified_perception"
    epoch = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert "train_loss_q4_no_context" in epoch and "train_loss_q1" in epoch
    assert "val_loss_q1" not in epoch and "val_loss_q4_no_context" not in epoch
    assert "test_loss_q1" not in res and "test_q8_l1" in res
    rec = json.loads((run / "test_predictions.jsonl").read_text().splitlines()[0])
    assert "q1" not in rec["answers"] and "q4" in rec["answers"]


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


def test_q9_l2_official_averages_the_waypoints_up_to_each_horizon():
    pred = torch.zeros(1, 6, 2)
    target = torch.zeros(1, 6, 2)
    target[:, :, 0] = torch.arange(1, 7).float()  # error i+1 metres at waypoint i
    s = q9_l2_sums(pred, target)
    assert s["q9_l2_official_1s"] == pytest.approx(1.5)  # mean(1, 2)
    assert s["q9_l2_official_2s"] == pytest.approx(2.5)  # mean(1..4)
    assert s["q9_l2_official_3s"] == pytest.approx(3.5)  # mean(1..6)
    assert s["q9_l2_official_avg"] == pytest.approx(2.5)


def test_selection_uses_the_mean_of_the_last_epochs(tmp_path, monkeypatch):
    """A single lucky epoch loses to a better 3-epoch average; early epochs are never chosen."""
    import smallgot.training.train as train_mod
    from smallgot.training.config import TrainConfig

    scores = iter([9.0, 9.0, 9.0, 5.0, 1.0, 5.0, 3.0, 3.0, 3.0, 9.0])  # epoch 4 alone is best
    monkeypatch.setattr(train_mod, "make_loader", lambda *a, **k: [make_batch(seed=0)])
    monkeypatch.setattr(train_mod, "evaluate",
                        lambda *a, **k: {"q9_l2_official_avg": next(scores), "q9_l2_avg": 0.0})
    cfg = TrainConfig(max_epochs=10, min_epochs=3, early_stop_patience=20, device="cpu")
    assert cfg.early_stop_metric == "val_q9_l2_official_avg" and cfg.selection_window == 3
    res = train_mod.train("s1", seed=0, cfg=cfg, s3_config=SMALL, out_dir=tmp_path, eval_test=False)
    # means: e2 9, e3 7.67, e4 5, e5 3.67, e6 3, e7 3.67, e8 3 (not lower), e9 5 -> epoch 6
    assert res["best_epoch"] == 6
    assert res["val_selection_score"] == pytest.approx(3.0) and res["val_q9_l2_official_avg"] == 3.0
