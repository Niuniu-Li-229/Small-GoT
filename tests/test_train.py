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
    assert ("q8_speed_acc" in metrics) == (name == "s3")
    path = tmp_path / "pred.jsonl"
    assert predict(model, loader, torch.device("cpu"), path) == 6
    rec = json.loads(path.read_text().splitlines()[0])
    assert set(rec) == {"scenario", "t", "asker", "answers"}
    assert len(rec["answers"]["q9"]["traj"]) == 6
    assert ("q4" in rec["answers"]) == (name == "s3")


def test_unknown_model_name():
    with pytest.raises(ValueError):
        build_model("s9")
