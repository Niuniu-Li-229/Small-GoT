import pytest
import torch

from smallgot.data.collate import collate_samples
from smallgot.data.fake import FakeDataset, make_fake_sample
from smallgot.interface import InterfaceError, validate_batch, validate_sample


def test_fake_samples_match_interface():
    ds = FakeDataset(size=20, seed=0)
    for i in range(len(ds)):
        validate_sample(ds[i])


def test_fake_dataset_is_deterministic():
    a, b = FakeDataset(size=4, seed=3)[2], FakeDataset(size=4, seed=3)[2]
    assert torch.equal(a["obj_feats"], b["obj_feats"])
    assert torch.equal(a["q9_traj"], b["q9_traj"])


def test_collate_pads_to_max_objects():
    g = torch.Generator().manual_seed(0)
    samples = [make_fake_sample(g, num_current=k) for k in (0, 3, 7)]
    batch = collate_samples(samples)
    validate_batch(batch)
    assert batch["obj_feats"].shape == (3, 14, 8)
    assert batch["obj_valid"].sum(1).tolist() == [0, 6, 14]
    assert batch["sample_id"] == ["fake"] * 3


def test_validate_rejects_wrong_shape():
    sample = make_fake_sample(torch.Generator().manual_seed(0), num_current=2)
    sample["q9_traj"] = torch.zeros(5, 2)
    with pytest.raises(InterfaceError, match="q9_traj"):
        validate_sample(sample)


def test_validate_rejects_missing_field():
    sample = make_fake_sample(torch.Generator().manual_seed(0), num_current=2)
    del sample["cav_plan"]
    with pytest.raises(InterfaceError, match="cav_plan"):
        validate_sample(sample)
