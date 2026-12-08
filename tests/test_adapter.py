import math
from pathlib import Path

import pytest
import torch

from smallgot.models.adapter import (
    DERIVED_ENCODER_KEYS,
    ENCODER_KEYS,
    AskerFrame,
    prepare_batch,
    wrap_angle,
)
from tests.fakes import make_batch

DATA_ROOT = Path(__file__).resolve().parents[1] / "Data" / "DMSTrack"


def _frame(b=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return AskerFrame(torch.randn(b, 2, generator=g) * 20,
                      (torch.rand(b, generator=g) * 2 - 1) * math.pi)


def test_points_round_trip():
    frame = _frame()
    xy = torch.randn(5, 3, 6, 2) * 30
    torch.testing.assert_close(frame.points_to_ego(frame.points_to_local(xy)), xy, atol=1e-4, rtol=0)
    yaw = (torch.rand(5, 7) * 2 - 1) * math.pi
    torch.testing.assert_close(wrap_angle(frame.yaw_to_ego(frame.yaw_to_local(yaw)) - yaw),
                               torch.zeros_like(yaw), atol=1e-5, rtol=0)


def test_local_frame_axes():
    """A point 1 m ahead of the asker maps to (1, 0); 1 m to its right (y-right convention) to (0, 1)."""
    yaw = torch.tensor([0.3])
    frame = AskerFrame(torch.tensor([[5.0, -2.0]]), yaw)
    ahead = frame.origin + torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
    right = frame.origin + torch.stack([-torch.sin(yaw), torch.cos(yaw)], -1)
    torch.testing.assert_close(frame.points_to_local(ahead), torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(frame.points_to_local(right), torch.tensor([[0.0, 1.0]]))


def test_asker_is_at_origin_and_distances_are_kept():
    batch = make_batch()
    mb = prepare_batch(batch)
    torch.testing.assert_close(mb.encoder["asker_state"][:, 1], torch.zeros(3, 3), atol=1e-5, rtol=0)
    # det -> label distances (used for the 2 m matching) are unchanged
    d_raw = torch.cdist(batch["encoder"]["det_boxes"][:, 1, :, :2], batch["labels"]["q4"]["pos"])
    d_loc = torch.cdist(mb.encoder["det_boxes"][:, 1, :, :2], mb.labels["q4"]["pos"])
    keep = batch["encoder"]["det_mask"][:, 1, :, None] & batch["labels"]["q4"]["valid"][:, None, :]
    torch.testing.assert_close(d_loc[keep], d_raw[keep], atol=1e-3, rtol=0)
    # L2 between own_plan and the Q9 label is unchanged too
    torch.testing.assert_close(mb.head_only["own_plan"], mb.labels["q9"]["traj"])


def test_ego_asker_is_unchanged():
    """The ego car is the origin of ego(t), so ego-asked samples are already in the asker frame."""
    batch = make_batch(asker_ids=[0, 0, 0])
    mb = prepare_batch(batch)
    for k in ("det_boxes", "other_cav_state"):
        torch.testing.assert_close(mb.encoder[k], batch["encoder"][k], atol=1e-5, rtol=0)
    torch.testing.assert_close(mb.head_only["other_cav_plan"], batch["encoder"]["other_cav_plan"], atol=1e-5, rtol=0)
    torch.testing.assert_close(mb.labels["q9"]["traj"], batch["labels"]["q9"]["traj"], atol=1e-5, rtol=0)


def test_padding_and_invalid_labels_stay_zero():
    mb = prepare_batch(make_batch())
    pad = ~mb.encoder["det_mask"]
    assert (mb.encoder["det_boxes"][pad] == 0).all()
    for q in ("q1", "q2", "q3", "q4", "q5", "q7"):
        assert (mb.labels[q]["pos"][~mb.labels[q]["valid"]] == 0).all(), q
    for q in ("q5", "q7"):
        neg = mb.labels[f"det_{q}"] == 0
        assert (mb.labels[f"det_{q}_future_3s"][neg] == 0).all(), q


def test_own_plan_is_kept_out_of_the_encoder_and_input_is_not_mutated():
    batch = make_batch()
    before = batch["encoder"]["det_boxes"].clone()
    mb = prepare_batch(batch)
    assert set(mb.encoder) == set(ENCODER_KEYS) | set(DERIVED_ENCODER_KEYS)
    assert "own_plan" not in mb.encoder and mb.encoder["other_cav_valid"].all()
    assert "other_cav_plan" not in mb.encoder  # Q6-only input, routed to head_only
    assert set(mb.head_only) == {"own_plan", "other_cav_plan"}
    torch.testing.assert_close(batch["encoder"]["det_boxes"], before)
    bad = {**batch, "encoder": {**batch["encoder"], "own_plan": batch["head_only"]["own_plan"]}}
    with pytest.raises(ValueError):
        prepare_batch(bad)


def test_no_other_cav_keeps_zeros():
    batch = make_batch()
    batch["encoder"]["other_cav_state"].zero_()
    batch["encoder"]["other_cav_plan"].zero_()
    mb = prepare_batch(batch, other_cav=False)
    assert (mb.encoder["other_cav_state"] == 0).all() and (mb.head_only["other_cav_plan"] == 0).all()
    assert not mb.encoder["other_cav_valid"].any()


def test_ego_frame_option_is_identity():
    batch = make_batch()
    mb = prepare_batch(batch, asker_frame=False)
    torch.testing.assert_close(mb.encoder["det_boxes"], batch["encoder"]["det_boxes"])
    torch.testing.assert_close(mb.head_only["own_plan"], batch["head_only"]["own_plan"])


def test_works_without_labels():
    batch = make_batch()
    del batch["labels"]
    assert prepare_batch(batch).labels is None


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="real data not downloaded")
def test_real_batch_in_asker_frame():
    from torch.utils.data import DataLoader, Subset

    from smallgot.data.torch_dataset import TorchSmallGoT

    ds = TorchSmallGoT("val")
    batch = next(iter(DataLoader(Subset(ds, range(0, len(ds), 7)), batch_size=len(range(0, len(ds), 7)))))
    mb = prepare_batch(batch)
    torch.testing.assert_close(mb.encoder["asker_state"][:, 1], torch.zeros(mb.batch_size, 3),
                               atol=1e-4, rtol=0)
    traj = mb.labels["q9"]["traj"]
    moving = traj[:, -1].norm(dim=-1) > 3
    assert (traj[moving, -1, 0] > 0).float().mean() > 0.95  # asker drives forward (+x)
    straight = moving & (batch["labels"]["q8"]["steer"] == 2)
    assert traj[straight, -1, 1].abs().median() < 1.5  # straight -> little lateral offset
    back = mb.frame.points_to_ego(traj)
    torch.testing.assert_close(back, batch["labels"]["q9"]["traj"], atol=1e-3, rtol=0)
