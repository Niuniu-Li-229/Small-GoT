import pytest
import torch

from smallgot.data.collate import collate_samples
from smallgot.data.fake import FakeDataset, make_fake_sample
from smallgot.interface import PER_OBJECT_FIELDS
from smallgot.models import DirectPlanner, EncoderConfig, S1Config, SceneEncoder, count_parameters

SMALL = dict(d_model=32, num_layers=2, num_heads=4, ff_dim=64, dropout=0.0)


def _batch(sizes=(0, 3, 7), with_cav=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    return collate_samples([make_fake_sample(g, num_current=k, with_cav=with_cav) for k in sizes])


@pytest.mark.parametrize("kind", ["transformer", "deepsets"])
def test_encoder_shapes(kind):
    enc = SceneEncoder(EncoderConfig(kind=kind, **SMALL))
    batch = _batch()
    out = enc(batch)
    b, n = batch["obj_valid"].shape
    assert out.obj_tokens.shape == (b, n, 32)
    assert out.scene.shape == (b, 32)
    assert out.ego_token.shape == out.cav_token.shape == (b, 32)
    assert torch.all(out.obj_tokens[~batch["obj_valid"]] == 0)


@pytest.mark.parametrize("kind", ["transformer", "deepsets"])
def test_no_objects_and_no_cav_is_finite(kind):
    model = DirectPlanner(S1Config(encoder=EncoderConfig(kind=kind, **SMALL)))
    out = model(_batch(sizes=(0, 0), with_cav=False))
    assert torch.isfinite(out["q9_traj"]).all()


@pytest.mark.parametrize("kind", ["transformer", "deepsets"])
def test_padding_does_not_change_output(kind):
    """A sample's prediction must not depend on how much padding its batch adds."""
    torch.manual_seed(0)
    model = DirectPlanner(S1Config(encoder=EncoderConfig(kind=kind, **SMALL))).eval()
    g = torch.Generator().manual_seed(1)
    small, big = make_fake_sample(g, num_current=2), make_fake_sample(g, num_current=15)
    alone = model(collate_samples([small]))["q9_traj"][0]
    padded = model(collate_samples([small, big]))["q9_traj"][0]
    torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-5)


def test_encoder_is_permutation_invariant_over_objects():
    torch.manual_seed(0)
    model = DirectPlanner(S1Config(encoder=EncoderConfig(**SMALL))).eval()
    batch = _batch(sizes=(6,))
    perm = torch.randperm(batch["obj_valid"].shape[1])
    shuffled = {k: (v[:, perm] if k in PER_OBJECT_FIELDS else v) for k, v in batch.items()}
    torch.testing.assert_close(model(batch)["q9_traj"], model(shuffled)["q9_traj"],
                               atol=1e-5, rtol=1e-5)


def test_s1_can_overfit_one_batch():
    torch.manual_seed(0)
    model = DirectPlanner(S1Config(encoder=EncoderConfig(**SMALL)))
    ds = FakeDataset(size=8, seed=0)
    batch = collate_samples([ds[i] for i in range(len(ds))])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = model.compute_loss(model(batch), batch)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.2 * first, (first, loss.item())


def test_parameter_count_is_reported():
    assert count_parameters(DirectPlanner()) > 0
