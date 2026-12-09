import torch

from smallgot.models import DirectPlanner, EncoderConfig, HeadConfig, S1Config, S3Config, SmallGoT, prepare_batch
from smallgot.models.answers import select_objects
from tests.fakes import make_batch

SMALL_ENC = EncoderConfig(d_model=32, num_layers=2, num_heads=4, ff_dim=64, dropout=0.0)


def _shapes(tree):
    return {k: (_shapes(v) if isinstance(v, dict) else (tuple(v.shape), v.dtype)) for k, v in tree.items()}


def test_select_objects_dedupes_and_caps():
    prob = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.55, 0.1]])
    xy = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]]])
    valid = torch.ones(1, 6, dtype=torch.bool)
    index, sel = select_objects(prob, xy, valid, threshold=0.5)
    assert index.tolist() == [[0, 2, 3]]  # 1 is a duplicate of 0 (within 2 m); at most 3
    assert sel.all()


def test_select_objects_threshold_and_padding():
    prob = torch.tensor([[0.9, 0.4, 0.95], [0.2, 0.3, 0.1]])
    xy = torch.tensor([[[0.0, 0.0], [5.0, 0.0], [9.0, 0.0]]] * 2)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    index, sel = select_objects(prob, xy, valid, threshold=0.5)
    assert sel.tolist() == [[True, False, False], [False, False, False]]
    assert index[0, 0] == 0  # the 0.95 detection is padding


def test_s3_answers_have_label_structure():
    model = SmallGoT(S3Config(encoder=SMALL_ENC, head=HeadConfig(hidden=32))).eval()
    batch = make_batch()
    mb = prepare_batch(batch)
    answers = model.to_answers(model(mb), mb)
    labels = {k: v for k, v in batch["labels"].items() if not k.startswith("det_")}
    assert _shapes(answers) == _shapes(labels)
    for q in ("q1", "q2", "q3", "q4", "q5", "q7"):
        assert (answers[q]["pos"][~answers[q]["valid"]] == 0).all()
    for q in ("q5", "q7"):
        assert (answers[q]["motion"][~answers[q]["valid"]] == -1).all()


def test_s5_answers_leave_out_q6_and_q7():
    model = SmallGoT(S3Config(encoder=SMALL_ENC, head=HeadConfig(hidden=32), graph="simplified_prediction")).eval()
    batch = make_batch()
    mb = prepare_batch(batch)
    answers = model.to_answers(model(mb), mb)
    labels = {k: v for k, v in batch["labels"].items() if not k.startswith("det_") and k not in ("q6", "q7")}
    assert _shapes(answers) == _shapes(labels)


def test_s4_answers_leave_out_q1_to_q3():
    model = SmallGoT(S3Config(encoder=SMALL_ENC, head=HeadConfig(hidden=32), graph="simplified_perception")).eval()
    batch = make_batch()
    mb = prepare_batch(batch)
    answers = model.to_answers(model(mb), mb)
    labels = {k: v for k, v in batch["labels"].items()
              if not k.startswith("det_") and k not in ("q1", "q2", "q3")}
    assert _shapes(answers) == _shapes(labels)


def test_oracle_outputs_reproduce_labels_in_ego_frame():
    """Outputs equal to the (asker-frame) labels must come back as the ego-frame labels."""
    model = SmallGoT(S3Config(encoder=SMALL_ENC, head=HeadConfig(hidden=32))).eval()
    batch = make_batch(n_dets=((6, 8), (5, 9), (7, 7)), n_obj=2, asker_ids=[1, 1, 0])
    mb = prepare_batch(batch)
    out = dict(model(mb))
    lab = mb.labels
    out["q9_traj"] = lab["q9"]["traj"]
    out["q4_logit"] = torch.where(lab["det_q4"] > 0, 10.0, -10.0)
    out["q6_future"] = lab["q6"]["future_3s"]
    answers = model.to_answers(out, mb)
    torch.testing.assert_close(answers["q9"]["traj"], batch["labels"]["q9"]["traj"], atol=1e-3, rtol=0)
    torch.testing.assert_close(answers["q6"]["future_3s"], batch["labels"]["q6"]["future_3s"], atol=1e-3, rtol=0)
    torch.testing.assert_close(answers["q6"]["pos"], batch["labels"]["q6"]["pos"], atol=1e-3, rtol=0)
    # every selected Q4 detection lies within 2 m of a ground-truth Q4 object, one per object
    gt = batch["labels"]["q4"]
    assert torch.equal(answers["q4"]["valid"].sum(1), gt["valid"].sum(1))
    for i in range(3):
        d = torch.cdist(answers["q4"]["pos"][i][answers["q4"]["valid"][i]], gt["pos"][i][gt["valid"][i]])
        assert (d.min(1).values < 2.0).all()


def test_s1_answers_are_in_ego_frame():
    model = DirectPlanner(S1Config(encoder=SMALL_ENC)).eval()
    batch = make_batch(asker_ids=[1, 1, 1])
    mb = prepare_batch(batch)
    answers = model.to_answers({"q9_traj": mb.labels["q9"]["traj"]}, mb)
    torch.testing.assert_close(answers["q9"]["traj"], batch["labels"]["q9"]["traj"], atol=1e-3, rtol=0)
