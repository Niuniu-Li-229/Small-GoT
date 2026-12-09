import copy

import pytest
import torch

from smallgot.models import (
    DirectPlanner,
    EncoderConfig,
    HeadConfig,
    S3Config,
    SmallGoT,
    count_parameters,
    matched_s1_config,
    prepare_batch,
)
from tests.fakes import make_batch

SMALL_ENC = EncoderConfig(d_model=32, num_layers=2, num_heads=4, ff_dim=64, dropout=0.0)
SMALL = dict(encoder=SMALL_ENC, head=HeadConfig(hidden=32))
DET_LABELS = ("det_q1", "det_q2", "det_q3", "det_q4", "det_q5", "det_q7")


def _model(**kwargs):
    torch.manual_seed(0)
    return SmallGoT(S3Config(**SMALL, **kwargs)).eval()


def _scramble_labels(batch, seed=123):
    """Replace every label with different random values of the same type and shape."""
    g = torch.Generator().manual_seed(seed)
    out = copy.deepcopy(batch)

    def scramble(v):
        if isinstance(v, dict):
            return {k: scramble(x) for k, x in v.items()}
        if v.dtype == torch.bool:
            return torch.rand(v.shape, generator=g) < 0.5
        if v.dtype == torch.long:
            return torch.randint(0, 2, v.shape, generator=g)
        return torch.rand(v.shape, generator=g) * 50

    out["labels"] = scramble(batch["labels"])
    return out


def _with_own_plan(batch, delta):
    out = copy.deepcopy(batch)
    out["head_only"]["own_plan"] = out["head_only"]["own_plan"] + delta
    return out


def test_output_shapes():
    model = _model()
    mb = prepare_batch(make_batch())
    out = model(mb)
    b, n = mb.encoder["det_mask"].shape[0], mb.encoder["det_mask"].shape[-1]
    for q in ("q1", "q2", "q3", "q4"):
        assert out[f"{q}_logit"].shape == (b, n)
    for q in ("q5", "q7"):
        assert out[f"{q}_motion_logits"].shape == (b, n, 4) and out[f"{q}_future"].shape == (b, n, 2)
    assert out["q6_notable_logit"].shape == (b,) and out["q6_future"].shape == (b, 2)
    assert out["q8_speed_logits"].shape == out["q8_steer_logits"].shape == (b, 5)
    assert out["q9_traj"].shape == (b, 6, 2)


@pytest.mark.parametrize("train", [True, False])
def test_no_detections_and_no_cav_is_finite(train):
    model = _model().train(train)
    batch = make_batch(n_dets=((0, 0), (0, 0)), has_prev=False)
    batch["encoder"]["other_cav_state"].zero_()
    batch["encoder"]["other_cav_plan"].zero_()
    mb = prepare_batch(batch, other_cav=False)
    out = model(mb)
    loss = model.compute_loss(out, mb)
    assert all(torch.isfinite(v).all() for v in out.values() if v.is_floating_point())
    assert torch.isfinite(loss["loss"])


def test_eval_outputs_do_not_depend_on_labels():
    """No leakage: at test time the model only uses inputs, never labels."""
    model = _model()
    batch = make_batch()
    a, b = model(prepare_batch(batch)), model(prepare_batch(_scramble_labels(batch)))
    for k in a:
        torch.testing.assert_close(a[k], b[k], msg=k)


def test_teacher_forcing_uses_ground_truth_answers():
    model = _model()
    batch = make_batch()
    a = model(prepare_batch(batch), use_gt_context=True)["q9_traj"]
    b = model(prepare_batch(_scramble_labels(batch)), use_gt_context=True)["q9_traj"]
    assert not torch.allclose(a, b)  # Q9 reads the (changed) ground-truth Q8 answer


def test_own_plan_reaches_only_the_allowed_heads():
    """Q2, Q6 (given Q4) and Q9 (given Q8) never read own_plan; Q1/Q3/Q4/Q5/Q7/Q8 do."""
    model = _model()
    batch = make_batch()
    a = model(prepare_batch(batch), use_gt_context=True)
    b = model(prepare_batch(_with_own_plan(batch, 5.0)), use_gt_context=True)
    for k in ("q2_logit", "q6_notable_logit", "q6_motion_logits", "q6_future", "q9_traj"):
        torch.testing.assert_close(a[k], b[k], msg=k)
    valid = a["det_valid"]
    for k in ("q1_logit", "q3_logit", "q4_logit", "q5_future", "q7_future"):
        assert not torch.allclose(a[k][valid], b[k][valid]), k
    assert not torch.allclose(a["q8_speed_logits"], b["q8_speed_logits"])


def test_q9_depends_on_own_plan_only_through_the_q8_class():
    """Wanjing's leak test: changing own_plan leaves Q9 bit-identical while the Q8 class is unchanged."""
    model = _model()
    batch = make_batch()
    a = model(prepare_batch(batch))
    for delta in (0.01, 0.1, 1.0, 10.0):
        b = model(prepare_batch(_with_own_plan(batch, delta)))
        same = ((a["q8_speed_logits"].argmax(-1) == b["q8_speed_logits"].argmax(-1))
                & (a["q8_steer_logits"].argmax(-1) == b["q8_steer_logits"].argmax(-1)))
        assert torch.equal(a["q9_traj"][same], b["q9_traj"][same]), delta


def test_padding_does_not_change_output():
    model = _model()
    alone = model(prepare_batch(make_batch(n_dets=((3, 4),), seed=1)))
    padded = model(prepare_batch(make_batch(n_dets=((3, 4), (40, 45)), seed=1)))
    for k in ("q9_traj", "q8_speed_logits", "q6_future"):
        torch.testing.assert_close(alone[k][0], padded[k][0], atol=1e-4, rtol=1e-4, msg=k)
    torch.testing.assert_close(alone["q7_future"][0, :4], padded["q7_future"][0, :4], atol=1e-4, rtol=1e-4)


def test_detection_permutation_permutes_per_detection_outputs():
    model = _model()
    batch = make_batch(n_dets=((9, 9),), n_obj=3)
    perm = torch.randperm(9)
    shuffled = copy.deepcopy(batch)
    for k in ("det_boxes", "det_score", "det_source", "det_mask"):
        shuffled["encoder"][k][:, 1, :9] = batch["encoder"][k][:, 1, perm]
    for k in DET_LABELS + ("det_q5_motion", "det_q5_future_3s", "det_q7_motion", "det_q7_future_3s"):
        shuffled["labels"][k][:, :9] = batch["labels"][k][:, perm]
    for gt in (False, True):
        a, b = model(prepare_batch(batch), use_gt_context=gt), model(prepare_batch(shuffled), use_gt_context=gt)
        torch.testing.assert_close(a["q9_traj"], b["q9_traj"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(a["q4_logit"][:, :9][:, perm], b["q4_logit"][:, :9], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("q4_rule,q7_rule", [(True, False), (False, True), (True, True)])
def test_rule_merge_fallbacks(q4_rule, q7_rule):
    model = _model(q4_rule_merge=q4_rule, q7_rule_merge=q7_rule)
    assert (model.q4_head is None) == q4_rule and (model.q7_head is None) == q7_rule
    mb = prepare_batch(make_batch())
    for train in (True, False):
        loss = model.train(train).compute_loss(model(mb), mb)
        assert ("loss_q4" in loss) != q4_rule and ("loss_q7" in loss) != q7_rule
        assert torch.isfinite(loss["loss"])


def test_s3_can_overfit_one_batch():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL))
    mb = prepare_batch(make_batch(n_dets=[(6, 8)] * 8))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = model.compute_loss(model(mb), mb)["loss"]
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


def test_nearest_detection_per_object_flags_one_detection_each():
    from smallgot.models.small_got import nearest_detection_per_object

    det_xy = torch.tensor([[[0.0, 0.0], [0.5, 0.0], [10.0, 0.0], [30.0, 0.0]]])
    det_valid = torch.tensor([[True, True, True, False]])
    obj_pos = torch.tensor([[[0.4, 0.0], [10.5, 0.0], [30.0, 0.0]]])  # third object only near padding
    obj_valid = torch.tensor([[True, True, True]])
    flags, obj = nearest_detection_per_object(obj_pos, obj_valid, det_xy, det_valid)
    assert flags.tolist() == [[0.0, 1.0, 1.0, 0.0]]  # the duplicate at (0, 0) is not flagged
    assert obj.tolist() == [[-1, 0, 1, -1]]


def test_objects_context_passes_at_most_three_distinct_objects():
    batch = make_batch(n_dets=((10, 30), (8, 20)), n_obj=3)
    # duplicate every current detection 0.3 m away, as when both CAVs see the same car
    enc = batch["encoder"]
    enc["det_boxes"][:, 1, 30:60] = enc["det_boxes"][:, 1, :30] + torch.tensor([0.3, 0, 0, 0, 0, 0, 0])
    enc["det_mask"][:, 1, 30:60] = enc["det_mask"][:, 1, :30]
    for k in ("det_score", "det_source"):
        enc[k][:, 1, 30:60] = enc[k][:, 1, :30]
    mb = prepare_batch(batch)
    labels_q4 = mb.labels["q4"]["valid"].sum(1).float()

    model = _model(obj_threshold=0.0)  # every detection passes the threshold
    out = model(mb)
    assert (out["ctx_q4"].sum(1) <= 3).all()
    xy = out["det_xy"]
    for i in range(2):
        sel = xy[i][out["ctx_q4"][i] > 0]
        assert (torch.pdist(sel) >= 2.0).all()  # no duplicates
    tf = model(mb, use_gt_context=True)["ctx_q4"].sum(1)
    torch.testing.assert_close(tf, labels_q4)  # one detection per ground-truth object

    model = _model(obj_threshold=0.0, context_mode="detections")
    out = model(mb)
    torch.testing.assert_close(out["ctx_q4"].sum(1), mb.encoder["det_mask"][:, 1].sum(1).float())
    tf = model(mb, use_gt_context=True)["ctx_q4"]
    torch.testing.assert_close(tf, (mb.labels["det_q4"] > 0).float())


@pytest.mark.parametrize("mode", ["objects", "detections"])
def test_context_modes_train_and_eval(mode):
    model = _model(context_mode=mode)
    mb = prepare_batch(make_batch())
    for train in (True, False):
        loss = model.train(train).compute_loss(model(mb), mb)
        assert torch.isfinite(loss["loss"])


def test_unknown_context_mode():
    with pytest.raises(ValueError):
        SmallGoT(S3Config(**SMALL, context_mode="soft"))


# --------------------------------------------------------------- S5: simplified prediction graph

def _s5_from(full: SmallGoT) -> SmallGoT:
    """S5 model with exactly the weights and config of `full` (as when loading an S3 checkpoint)."""
    from dataclasses import replace

    s5 = SmallGoT(replace(full.config, graph="simplified_prediction")).eval()
    s5.load_state_dict(full.state_dict())  # strict: both graphs build the same modules
    return s5


def test_unknown_graph():
    with pytest.raises(ValueError):
        SmallGoT(S3Config(**SMALL, graph="simplified_everything"))


@pytest.mark.parametrize("gt", [False, True])
def test_simplified_prediction_skips_q6_q7_and_keeps_q1_to_q5(gt):
    full = _model(obj_threshold=0.0)  # select objects even with untrained heads, so Q5/Q7 answers are non-empty
    s5 = _s5_from(full)
    mb = prepare_batch(make_batch())
    a, b = full(mb, use_gt_context=gt), s5(mb, use_gt_context=gt)
    assert not any(k.startswith(("q6_", "q7_")) for k in b)
    for k in ("q1_logit", "q2_logit", "q3_logit", "q4_logit", "q5_motion_logits", "q5_future", "ctx_q4"):
        torch.testing.assert_close(a[k], b[k], msg=k)
    assert not torch.allclose(a["q8_speed_logits"], b["q8_speed_logits"])  # Q8 now reads Q5, not Q7


def test_simplified_prediction_q8_reads_q5_not_q6_q7():
    """Changing the Q6 / Q7 heads leaves S5 unchanged; changing the Q5 head changes Q8."""
    full = _model(obj_threshold=0.0)  # see above
    mb = prepare_batch(make_batch())
    base = _s5_from(full)(mb)
    for head in ("q6_head", "q7_head"):
        other = _s5_from(full)
        with torch.no_grad():
            for p in getattr(other, head).parameters():
                p.add_(1.0)
        out = other(mb)
        for k in ("q8_speed_logits", "q8_steer_logits", "q9_traj"):
            torch.testing.assert_close(base[k], out[k], msg=f"{head} {k}")
    other = _s5_from(full)
    with torch.no_grad():
        for p in other.q5_head.parameters():
            p.add_(0.5)
    assert not torch.allclose(base["q8_speed_logits"], other(mb)["q8_speed_logits"])


def test_simplified_prediction_loss_and_leak_rules():
    s5 = _s5_from(_model())
    mb = prepare_batch(make_batch())
    loss = s5.compute_loss(s5(mb), mb)
    assert "loss_q6" not in loss and "loss_q7" not in loss and torch.isfinite(loss["loss"])
    # Q9 still depends on own_plan only through the Q8 class.
    batch = make_batch()
    a = s5(prepare_batch(batch))
    for delta in (0.1, 1.0, 10.0):
        b = s5(prepare_batch(_with_own_plan(batch, delta)))
        same = ((a["q8_speed_logits"].argmax(-1) == b["q8_speed_logits"].argmax(-1))
                & (a["q8_steer_logits"].argmax(-1) == b["q8_steer_logits"].argmax(-1)))
        assert torch.equal(a["q9_traj"][same], b["q9_traj"][same]), delta
    # and test-time outputs never read labels
    c = s5(prepare_batch(_scramble_labels(batch)))
    for k in a:
        torch.testing.assert_close(a[k], c[k], msg=k)


# ------------------------------------------------------------- S4: simplified perception graph

def _s4(**kwargs) -> SmallGoT:
    return _model(graph="simplified_perception", **kwargs)


def _with_weights(model: SmallGoT, graph: str) -> SmallGoT:
    """Same weights and config as `model`, on another graph (strict load: same modules)."""
    from dataclasses import replace

    other = SmallGoT(replace(model.config, graph=graph)).train(model.training)
    other.load_state_dict(model.state_dict())
    return other


@pytest.mark.parametrize("gt", [False, True])
def test_simplified_perception_skips_q1_to_q3_at_test_time(gt):
    s4 = _s4(obj_threshold=0.0)
    mb = prepare_batch(make_batch())
    out = s4(mb, use_gt_context=gt)
    assert not any(k.startswith(("q1_", "q2_", "q3_", "ctx_q1", "ctx_q2", "ctx_q3", "q4_no_context")) for k in out)
    for k in ("q4_logit", "q5_future", "q6_notable_logit", "q7_future", "q8_speed_logits", "q9_traj", "ctx_q4"):
        assert k in out, k
    # Q1-Q3 heads are not used: changing them changes nothing.
    other = _with_weights(s4, "simplified_perception")
    with torch.no_grad():
        for head in (other.q1_head, other.q2_head, other.q3_head):
            for p in head.parameters():
                p.add_(1.0)
    b = other(mb, use_gt_context=gt)
    for k in out:
        torch.testing.assert_close(out[k], b[k], msg=k)


def test_simplified_perception_q4_has_no_context_but_reads_own_plan():
    s4 = _s4()
    mb = prepare_batch(make_batch())
    valid = mb.encoder["det_mask"][:, 1]
    # Test-time Q4 = the training-time "no context" Q4 output (same head, same empty context).
    test_q4 = s4(mb)["q4_logit"]
    train_q4 = s4.train()(mb)["q4_no_context_logit"]  # dropout 0, so train and eval agree
    torch.testing.assert_close(test_q4, train_q4)
    # ... and differs from Q4 with the Q1/Q3 context of the full graph (same weights).
    full_q4 = _with_weights(s4.eval(), "full")(mb, use_gt_context=True)["q4_logit"]
    assert not torch.allclose(test_q4[valid], full_q4[valid])
    # own_plan is part of the Q4 question, with or without context.
    moved = s4(prepare_batch(_with_own_plan(make_batch(), 5.0)))["q4_logit"]
    assert not torch.allclose(test_q4[valid], moved[valid])


def test_simplified_perception_training_is_s3_plus_the_no_context_q4_loss():
    s3 = _model().train()
    s4 = _with_weights(s3, "simplified_perception")
    mb = prepare_batch(make_batch())
    a, b = s3(mb), s4(mb)
    assert "q4_no_context_logit" not in a and "q4_no_context_logit" in b
    for k in a:  # the full graph, unchanged
        torch.testing.assert_close(a[k], b[k], msg=k)
    la, lb = s3.compute_loss(a, mb), s4.compute_loss(b, mb)
    assert "loss_q4_no_context" not in la and torch.isfinite(lb["loss_q4_no_context"])
    torch.testing.assert_close(lb["loss"], la["loss"] + lb["loss_q4_no_context"])  # weight 1
    for q in ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"):
        torch.testing.assert_close(la[f"loss_{q}"], lb[f"loss_{q}"], msg=q)


def test_simplified_perception_eval_loss_and_leak_rules():
    s4 = _s4()
    batch = make_batch()
    mb = prepare_batch(batch)
    loss = s4.compute_loss(s4(mb), mb)
    assert not any(f"loss_{q}" in loss for q in ("q1", "q2", "q3", "q4_no_context"))
    assert "loss_q4" in loss and torch.isfinite(loss["loss"])
    a = s4(mb)
    c = s4(prepare_batch(_scramble_labels(batch)))  # test-time outputs never read labels
    for k in a:
        torch.testing.assert_close(a[k], c[k], msg=k)
    for delta in (0.1, 1.0, 10.0):  # Q9 depends on own_plan only through the Q8 class
        b = s4(prepare_batch(_with_own_plan(batch, delta)))
        same = ((a["q8_speed_logits"].argmax(-1) == b["q8_speed_logits"].argmax(-1))
                & (a["q8_steer_logits"].argmax(-1) == b["q8_steer_logits"].argmax(-1)))
        assert torch.equal(a["q9_traj"][same], b["q9_traj"][same]), delta


def test_s4_and_s3_checkpoints_are_interchangeable():
    """Same modules: S4 weights load strictly into S3 (sanity check on the full graph) and back."""
    s4, s3 = _s4(), _model()
    assert s4.state_dict().keys() == s3.state_dict().keys()
    assert count_parameters(s4) == count_parameters(s3)
    full = _with_weights(s4, "full")
    out = full(prepare_batch(make_batch()))
    assert "q1_logit" in out and "q7_future" in out and "q4_no_context_logit" not in out
    _with_weights(s3, "simplified_perception")  # strict load the other way


def test_simplified_perception_needs_the_q4_head():
    with pytest.raises(ValueError):
        _s4(q4_rule_merge=True)


def _with_cav_plan(batch, delta):
    out = copy.deepcopy(batch)
    out["encoder"]["other_cav_plan"] = out["encoder"]["other_cav_plan"] + delta
    return out


def test_other_cav_plan_reaches_only_q6():
    """As in V2V-GoT, only the Q6 question contains the other CAV's plan (Q7 sees Q6's answer)."""
    model = _model()
    batch = make_batch()
    a = model(prepare_batch(batch), use_gt_context=True)  # Q7 then reads Q6's label, not its output
    b = model(prepare_batch(_with_cav_plan(batch, 5.0)), use_gt_context=True)
    for k in ("q1_logit", "q2_logit", "q3_logit", "q4_logit", "q5_future", "q7_future",
              "q8_speed_logits", "q9_traj"):
        torch.testing.assert_close(a[k], b[k], msg=k)
    assert not torch.allclose(a["q6_notable_logit"], b["q6_notable_logit"])
    assert not torch.allclose(a["q6_future"], b["q6_future"])


def test_encoder_rejects_other_cav_plan_unless_legacy():
    mb = prepare_batch(make_batch())
    model = _model()
    with pytest.raises(ValueError):
        model.encoder({**mb.encoder, "other_cav_plan": mb.head_only["other_cav_plan"]})


def test_legacy_option_feeds_the_plan_to_the_encoder():
    """Runs trained before 2026-12-05 (results/s1, s3) had the plan in the encoder."""
    from dataclasses import replace

    torch.manual_seed(0)
    cfg = S3Config(**SMALL)
    model = SmallGoT(replace(cfg, encoder=replace(cfg.encoder, other_cav_plan_input=True))).eval()
    assert model.cav_plan_embed is None
    batch = make_batch()
    a = model(prepare_batch(batch), use_gt_context=True)
    b = model(prepare_batch(_with_cav_plan(batch, 5.0)), use_gt_context=True)
    assert not torch.allclose(a["q9_traj"], b["q9_traj"])  # through the encoder


def test_q8_own_plan_embedding_is_separate():
    """Q8 reads own_plan through its own embedding; the shared one no longer feeds Q8."""
    model = _model()
    assert model.q8_plan_embed is not None
    batch = make_batch()
    mb = prepare_batch(batch)
    base = model(mb, use_gt_context=True)
    with torch.no_grad():
        for p in model.plan_embed.parameters():
            p.add_(0.5)
    shared = model(mb, use_gt_context=True)
    torch.testing.assert_close(base["q8_speed_logits"], shared["q8_speed_logits"])  # Q7 answer is the label here
    assert not torch.allclose(base["q1_logit"][base["det_valid"]], shared["q1_logit"][base["det_valid"]])
    with torch.no_grad():
        for p in model.q8_plan_embed.parameters():
            p.add_(0.5)
    assert not torch.allclose(shared["q8_speed_logits"], model(mb, use_gt_context=True)["q8_speed_logits"])
    legacy = _model(q8_own_plan_embed=False)
    assert legacy.q8_plan_embed is None


# --------------------------------------------------------------------------- supplementary switches

def _zero_last_layer(head):
    last = head[-1] if isinstance(head, torch.nn.Sequential) else head.net[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)


def test_constant_velocity_plan_matches_s0_and_any_frame():
    """p(t) + 5 (k + 1) (p(t) - p(t-1)), the S0 formula; the same trajectory in ego and asker frames."""
    from smallgot.models.direct_planner import constant_velocity_plan

    batch = make_batch()
    ego = prepare_batch(batch, asker_frame=False)
    local = prepare_batch(batch)
    state = ego.encoder["asker_state"][..., :2]
    k = torch.arange(1, 7).float().view(1, 6, 1) * 5
    expected = state[:, 1:2] + k * (state[:, 1:2] - state[:, 0:1])
    torch.testing.assert_close(constant_velocity_plan(ego.encoder), expected)
    torch.testing.assert_close(local.frame.points_to_ego(constant_velocity_plan(local.encoder)), expected)
    no_prev = prepare_batch(make_batch(has_prev=False))
    cv = constant_velocity_plan(no_prev.encoder)
    torch.testing.assert_close(cv, no_prev.encoder["asker_state"][:, 1:2, :2].expand_as(cv))


@pytest.mark.parametrize("name", ["s1", "s3"])
def test_cv_residual_adds_the_constant_velocity_plan(name):
    from smallgot.models.direct_planner import constant_velocity_plan

    torch.manual_seed(0)
    cfg = S3Config(**SMALL, q9_cv_residual=True)
    model = (SmallGoT(cfg) if name == "s3" else DirectPlanner(matched_s1_config(cfg))).eval()
    assert getattr(model.config, "q9_cv_residual")
    _zero_last_layer(model.q9_head)
    mb = prepare_batch(make_batch())
    torch.testing.assert_close(model(mb)["q9_traj"], constant_velocity_plan(mb.encoder))


def test_residual_off_keeps_the_head_output():
    torch.manual_seed(0)
    model = SmallGoT(S3Config(**SMALL)).eval()
    _zero_last_layer(model.q9_head)
    assert torch.count_nonzero(model(prepare_batch(make_batch()))["q9_traj"]) == 0


def test_constant_velocity_own_plan_ignores_the_true_plan():
    """own_plan_source="constant_velocity": no head reads the true plan, in training or testing."""
    model = _model(own_plan_source="constant_velocity")
    batch = make_batch()
    for gt in (True, False):
        a = model(prepare_batch(batch), use_gt_context=gt)
        b = model(prepare_batch(_with_own_plan(batch, 5.0)), use_gt_context=gt)
        for k in a:
            torch.testing.assert_close(a[k], b[k], msg=k)
    with pytest.raises(ValueError):
        _model(own_plan_source="future")
