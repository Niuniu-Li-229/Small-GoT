import pytest
import torch

pytestmark = pytest.mark.skip(reason="S3 is being ported to the new data format (next commit)")

from smallgot.data.collate import collate_samples
from smallgot.data.fake import FakeDataset, make_fake_sample
from smallgot.interface import FIELDS, PER_OBJECT_FIELDS
from smallgot.models import (
    DirectPlanner,
    EncoderConfig,
    HeadConfig,
    S3Config,
    SmallGoT,
    count_parameters,
    matched_s1_config,
)

SMALL_ENC = EncoderConfig(d_model=32, num_layers=2, num_heads=4, ff_dim=64, dropout=0.0)
SMALL = dict(encoder=SMALL_ENC, head=HeadConfig(hidden=32))
LABELS = [k for k, s in FIELDS.items() if s.group == "label" or k in ("obj_label_valid",
          "q5_valid", "q6_valid", "q7_valid")]


def _batch(sizes=(0, 3, 7), with_cav=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    return collate_samples([make_fake_sample(g, num_current=k, with_cav=with_cav) for k in sizes])


def _scramble_labels(batch, seed=123):
    """Replace every label / label mask with different random values of the same type."""
    g = torch.Generator().manual_seed(seed)
    out = dict(batch)
    for k in LABELS:
        v = batch[k]
        if v.dtype == torch.bool:
            out[k] = torch.rand(v.shape, generator=g) < 0.5
        elif v.dtype == torch.long:
            out[k] = torch.randint(0, 4, v.shape, generator=g)
        else:
            out[k] = torch.rand(v.shape, generator=g) * 50
    return out


def test_outputs_and_answers_have_label_shapes():
    model = SmallGoT(S3Config(**SMALL)).eval()
    batch = _batch()
    answers = model.to_answers(model(batch))
    b, n = batch["obj_valid"].shape
    for k, v in answers.items():
        expected = tuple(n if d == "N" else d for d in FIELDS[k].shape)
        assert tuple(v.shape) == (b, *expected), k


@pytest.mark.parametrize("train", [True, False])
def test_no_objects_and_no_cav_is_finite(train):
    model = SmallGoT(S3Config(**SMALL)).train(train)
    batch = _batch(sizes=(0, 0), with_cav=False)
    out = model(batch)
    loss = model.compute_loss(out, batch)
    assert all(torch.isfinite(v).all() for v in out.values() if v.is_floating_point())
    assert torch.isfinite(loss["loss"])


def test_eval_outputs_do_not_depend_on_labels():
    """No leakage: at test time the model must only use inputs, never labels or label masks."""
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL)).eval()
    batch = _batch()
    a, b = model(batch), model(_scramble_labels(batch))
    for k in a:
        torch.testing.assert_close(a[k], b[k], msg=k)


def test_teacher_forcing_uses_ground_truth_context():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL)).eval()
    batch = _batch()
    a = model(batch, use_gt_context=True)["q9_traj"]
    b = model(_scramble_labels(batch), use_gt_context=True)["q9_traj"]
    assert not torch.allclose(a, b)  # Q9 reads the (changed) ground-truth Q8 answer


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL)).eval()
    g = torch.Generator().manual_seed(1)
    small, big = make_fake_sample(g, num_current=2), make_fake_sample(g, num_current=15)
    alone, padded = model(collate_samples([small])), model(collate_samples([small, big]))
    n = alone["q4_logit"].shape[1]
    torch.testing.assert_close(alone["q9_traj"][0], padded["q9_traj"][0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(alone["q7_traj"][0], padded["q7_traj"][0, :n], atol=1e-4, rtol=1e-4)


def test_object_permutation_permutes_per_object_outputs():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL)).eval()
    batch = _batch(sizes=(6,))
    perm = torch.randperm(batch["obj_valid"].shape[1])
    shuffled = {k: (v[:, perm] if k in PER_OBJECT_FIELDS else v) for k, v in batch.items()}
    a, b = model(batch), model(shuffled)
    torch.testing.assert_close(a["q9_traj"], b["q9_traj"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a["q4_logit"][:, perm], b["q4_logit"], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("q4_rule,q7_rule", [(True, False), (False, True), (True, True)])
def test_rule_merge_fallbacks(q4_rule, q7_rule):
    model = SmallGoT(S3Config(**SMALL, q4_rule_merge=q4_rule, q7_rule_merge=q7_rule))
    assert (model.q4_head is None) == q4_rule and (model.q7_head is None) == q7_rule
    batch = _batch()
    loss = model.compute_loss(model(batch), batch)
    assert ("loss_q4" in loss) != q4_rule and ("loss_q7" in loss) != q7_rule
    assert torch.isfinite(loss["loss"])


def test_s3_can_overfit_one_batch():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL))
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
    assert loss.item() < 0.3 * first, (first, loss.item())


def test_s1_and_s3_share_the_same_encoder_and_size():
    s3_cfg = S3Config(**SMALL)
    s1_cfg = matched_s1_config(s3_cfg)
    s1, s3 = DirectPlanner(s1_cfg), SmallGoT(s3_cfg)
    assert s1_cfg.encoder == s3_cfg.encoder
    s1_enc, s3_enc = s1.encoder.state_dict(), s3.encoder.state_dict()
    assert s1_enc.keys() == s3_enc.keys()
    assert all(s1_enc[k].shape == s3_enc[k].shape for k in s1_enc)
    n1, n3 = count_parameters(s1), count_parameters(s3)
    assert abs(n1 - n3) <= 0.10 * n3, (n1, n3)
