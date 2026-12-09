import json
from dataclasses import asdict

import pytest
import torch

from smallgot.models import EncoderConfig, HeadConfig, S3Config, SmallGoT, prepare_batch
from smallgot.training.s5 import load_s3, s3_config_from_dict
from tests.fakes import make_batch

SMALL = S3Config(encoder=EncoderConfig(d_model=32, num_layers=1, num_heads=4, ff_dim=64, dropout=0.0),
                 head=HeadConfig(hidden=32))


def _fake_s3_run(tmp_path, model_name="s3"):
    torch.manual_seed(0)
    model = SmallGoT(SMALL).eval()
    run = tmp_path / "seed0"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"model": model_name, "model_config": asdict(SMALL)}))
    torch.save(model.state_dict(), run / "best.pt")
    return run, model


def test_config_round_trip():
    assert s3_config_from_dict(json.loads(json.dumps(asdict(SMALL)))) == SMALL


def test_load_s3_keeps_weights_and_switches_graph(tmp_path):
    run, trained = _fake_s3_run(tmp_path)
    mb = prepare_batch(make_batch())

    full = load_s3(run, graph="full")
    assert full.config.graph == "full" and not full.training
    for k, v in trained(mb).items():
        torch.testing.assert_close(full(mb)[k], v, msg=k)  # re-tests S3 exactly

    s5 = load_s3(run)
    assert s5.config.graph == "simplified_prediction"
    out = s5(mb)
    assert "q7_future" not in out and "q6_future" not in out
    torch.testing.assert_close(out["q4_logit"], trained(mb)["q4_logit"])


def test_load_s3_accepts_s4_runs_for_the_full_graph_check(tmp_path):
    from dataclasses import replace

    run, _ = _fake_s3_run(tmp_path, model_name="s4")
    cfg = json.loads((run / "config.json").read_text())
    cfg["model_config"] = asdict(replace(SMALL, graph="simplified_perception"))
    (run / "config.json").write_text(json.dumps(cfg))
    full = load_s3(run, graph="full")
    assert full.config.graph == "full" and "q1_logit" in full(prepare_batch(make_batch()))


def test_load_s3_rejects_other_models(tmp_path):
    run, _ = _fake_s3_run(tmp_path, model_name="s1")
    with pytest.raises(ValueError):
        load_s3(run)
