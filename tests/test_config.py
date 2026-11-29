import pytest
import torch

from smallgot.models import (
    DirectPlanner,
    EncoderConfig,
    HeadConfig,
    S1Config,
    S3Config,
    count_parameters,
    match_s1_to_param_count,
)
from smallgot.models.config import GOT_NODES
from smallgot.training import TrainConfig, build_optimizer, build_scheduler


def test_s1_and_s3_default_to_the_same_encoder():
    assert S1Config().encoder == S3Config().encoder
    assert set(S3Config().loss_weights) == set(GOT_NODES)


def test_head_depth_and_width_change_size():
    small = count_parameters(DirectPlanner(S1Config(q9_head=HeadConfig(hidden=64))))
    wide = count_parameters(DirectPlanner(S1Config(q9_head=HeadConfig(hidden=512))))
    deep = count_parameters(DirectPlanner(S1Config(q9_head=HeadConfig(hidden=64, num_layers=3))))
    assert small < deep < wide


def test_match_s1_to_param_count_changes_only_the_head():
    base = S1Config(encoder=EncoderConfig(d_model=32, num_layers=1, ff_dim=64))
    target = int(count_parameters(DirectPlanner(base)) * 1.6)
    cfg = match_s1_to_param_count(target, base)
    assert cfg.encoder == base.encoder
    got = count_parameters(DirectPlanner(cfg))
    assert abs(got - target) <= 0.10 * target


def test_match_s1_rejects_unreachable_target():
    base = S1Config(encoder=EncoderConfig(d_model=32, num_layers=1, ff_dim=64))
    with pytest.raises(ValueError):
        match_s1_to_param_count(10, base)  # smaller than the encoder alone


def test_optimizer_skips_decay_on_norms_embeddings_and_biases():
    model = DirectPlanner(S1Config(encoder=EncoderConfig(d_model=32, num_layers=1, ff_dim=64)))
    decay, no_decay = build_optimizer(model, TrainConfig()).param_groups
    assert decay["weight_decay"] > 0 and no_decay["weight_decay"] == 0
    assert all(p.ndim >= 2 for p in decay["params"])
    emb = model.encoder.embed.frame_emb.weight
    mlp_w = model.encoder.embed.det_mlp[0].weight
    assert any(p is emb for p in no_decay["params"])
    assert any(p is mlp_w for p in decay["params"])
    n_params = sum(1 for _ in model.parameters())
    assert len(decay["params"]) + len(no_decay["params"]) == n_params


def test_scheduler_warms_up_then_decays():
    cfg = TrainConfig(lr=1.0, warmup_ratio=0.1, min_lr_ratio=0.0)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=cfg.lr)
    sched = build_scheduler(opt, cfg, total_steps=100)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9]  # warmup
    assert max(lrs) == pytest.approx(1.0)
    assert lrs[-1] < 0.01  # cosine to ~0


def test_default_s1_and_s3_sizes_match():
    from smallgot.models import SmallGoT, matched_s1_config

    s3 = S3Config()
    s1 = matched_s1_config(s3)
    n1, n3 = count_parameters(DirectPlanner(s1)), count_parameters(SmallGoT(s3))
    assert s1.encoder == s3.encoder and s1.q9_head.num_layers == 2
    assert abs(n1 - n3) <= 0.10 * n3, (n1, n3)
