import pytest
import torch

from smallgot.models import DirectPlanner, EncoderConfig, S1Config, SceneEncoder, count_parameters, prepare_batch
from tests.fakes import make_batch

SMALL = dict(d_model=32, num_layers=2, num_heads=4, ff_dim=64, dropout=0.0)
KINDS = ["transformer", "deepsets"]


def _mb(**kwargs):
    return prepare_batch(make_batch(**kwargs))


def _s1(kind="transformer"):
    torch.manual_seed(0)
    return DirectPlanner(S1Config(encoder=EncoderConfig(kind=kind, **SMALL))).eval()


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_shapes(kind):
    enc = SceneEncoder(EncoderConfig(kind=kind, **SMALL))
    mb = _mb()
    out = enc(mb.encoder)
    b, n_max = mb.encoder["det_mask"].shape[0], mb.encoder["det_mask"].shape[-1]
    assert out.det_tokens.shape == (b, n_max, 32)
    assert out.scene.shape == out.asker_token.shape == out.cav_token.shape == (b, 32)
    assert torch.equal(out.det_valid, mb.encoder["det_mask"][:, 1])
    assert torch.all(out.det_tokens[~out.det_valid] == 0)


def test_encoder_rejects_own_plan():
    mb = _mb()
    enc = SceneEncoder(EncoderConfig(**SMALL))
    with pytest.raises(ValueError):
        enc({**mb.encoder, "own_plan": mb.head_only["own_plan"]})


@pytest.mark.parametrize("kind", KINDS)
def test_no_detections_and_no_cav_is_finite(kind):
    batch = make_batch(n_dets=((0, 0), (0, 0)), has_prev=False)
    batch["encoder"]["other_cav_state"].zero_()
    batch["encoder"]["other_cav_plan"].zero_()
    out = _s1(kind)(prepare_batch(batch, other_cav=False))
    assert torch.isfinite(out["q9_traj"]).all()


@pytest.mark.parametrize("kind", KINDS)
def test_padding_does_not_change_output(kind):
    """A sample's prediction must not depend on the other samples in its batch."""
    model = _s1(kind)
    alone = model(_mb(n_dets=((3, 2),), seed=1))["q9_traj"][0]
    batch = make_batch(n_dets=((3, 2), (40, 45)), seed=1)
    padded = model(prepare_batch(batch))["q9_traj"][0]
    torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-5)


def test_encoder_is_permutation_invariant_over_detections():
    model = _s1()
    batch = make_batch(n_dets=((9, 9),))
    perm = torch.randperm(9)
    shuffled = {**batch, "encoder": dict(batch["encoder"])}
    for k in ("det_boxes", "det_score", "det_source", "det_mask"):
        v = shuffled["encoder"][k].clone()
        v[:, 1, :9] = v[:, 1, perm]
        shuffled["encoder"][k] = v
    torch.testing.assert_close(model(prepare_batch(batch))["q9_traj"],
                               model(prepare_batch(shuffled))["q9_traj"], atol=1e-5, rtol=1e-5)


def test_missing_previous_frame_ignores_t_minus_1_boxes():
    model = _s1()
    a = make_batch(n_dets=((5, 6),), has_prev=False, seed=3)
    b = make_batch(n_dets=((5, 6),), has_prev=False, seed=3)
    b["encoder"]["det_boxes"][:, 0] += 7.0  # change only the (unused) t-1 slot
    torch.testing.assert_close(model(prepare_batch(a))["q9_traj"], model(prepare_batch(b))["q9_traj"])


def test_s1_does_not_read_own_plan_or_labels():
    model = _s1()
    batch = make_batch()
    ref = model(prepare_batch(batch))["q9_traj"]
    changed = {**batch, "head_only": {"own_plan": batch["head_only"]["own_plan"] + 10.0},
               "labels": {**batch["labels"], "q9": {"traj": batch["labels"]["q9"]["traj"] * 0}}}
    torch.testing.assert_close(model(prepare_batch(changed))["q9_traj"], ref)


def test_s1_can_overfit_one_batch():
    torch.manual_seed(0)
    model = DirectPlanner(S1Config(encoder=EncoderConfig(**SMALL)))
    mb = _mb(n_dets=[(6, 8)] * 8)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = model.compute_loss(model(mb), mb)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.2 * first, (first, loss.item())


def test_parameter_count_is_reported():
    assert count_parameters(DirectPlanner()) > 0


def test_s1_does_not_read_the_other_cav_plan():
    model = _s1()
    batch = make_batch()
    ref = model(prepare_batch(batch))["q9_traj"]
    changed = {**batch, "encoder": {**batch["encoder"], "other_cav_plan": batch["encoder"]["other_cav_plan"] + 10.0}}
    torch.testing.assert_close(model(prepare_batch(changed))["q9_traj"], ref)
