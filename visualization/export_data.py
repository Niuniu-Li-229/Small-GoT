"""Export every intermediate value of the trained S3 model (results/s3/seed0/best.pt) for the page.

For each test sample in common.SAMPLES it records:

* step 0, raw input: boxes, poses, plans and labels in the asker frame (metres);
* step 1, tokens: per token the 9 / 5 / 8 input numbers, the MLP hidden layer, the MLP output,
  the added embeddings and the final 128-number token;
* step 2, Transformer: per layer the LayerNorm output, Q / K / V, the attention weights of the
  4 heads, the attention output, the feed-forward hidden layer and the layer output. The layer
  is recomputed by hand from the checkpoint weights and checked against PyTorch's own result;
* step 3, heads: every node's answer (test-time graph, the model's own answers as context),
  next to the label;
* step 4, losses: every node loss, in test mode and with teacher forcing (training mode).

It also writes the training curves of the real runs (results/s3/seed*/metrics.jsonl) and the
test-set results: per-sample Q9 L2 over the whole test split, and the test metrics of 3 seeds.

    conda run -n smallgot python -m visualization.export_data
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from smallgot.data.dataset import CAVS, SPLIT_DIR
from smallgot.data.torch_dataset import TorchSmallGoT
from smallgot.models.adapter import prepare_batch
from smallgot.models.constants import CURRENT
from smallgot.training.train import build_model
from visualization.common import (CHECKPOINT, MOTION, REPO, SAMPLES, SPEED, STEER, one_batch, tolist,
                                  write_js)

NODES = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"]


def official_l2(pred, target):
    d = (pred - target).norm(dim=-1)
    return torch.stack([d[:, :i + 1].mean(1) for i in (1, 3, 5)], 1).mean(1)


def mlp_steps(seq, x):
    """Linear -> GELU -> Dropout(eval: no-op) -> Linear; returns hidden (after GELU) and output."""
    h = seq[1](seq[0](x))
    return h, seq[3](h)


def manual_layer(layer, x, pad_mask):
    """One nn.TransformerEncoderLayer (norm_first=True), step by step. x [1, T, D]."""
    attn = layer.self_attn
    d, nh = attn.embed_dim, attn.num_heads
    hd = d // nh
    a_in = layer.norm1(x)
    qkv = F.linear(a_in, attn.in_proj_weight, attn.in_proj_bias)  # [1, T, 3D]
    q, k, v = qkv.split(d, -1)
    split = lambda t: t.view(1, -1, nh, hd).transpose(1, 2)  # [1, H, T, hd]  # noqa: E731
    qh, kh, vh = split(q), split(k), split(v)
    scores = qh @ kh.transpose(-1, -2) / math.sqrt(hd)  # [1, H, T, T]
    scores = scores.masked_fill(pad_mask.view(1, 1, 1, -1), float("-inf"))
    weights = scores.softmax(-1)
    heads = weights @ vh  # [1, H, T, hd]
    concat = heads.transpose(1, 2).reshape(1, -1, d)
    attn_out = attn.out_proj(concat)
    x1 = x + attn_out
    f_in = layer.norm2(x1)
    f_hidden = layer.activation(layer.linear1(f_in))
    f_out = layer.linear2(f_hidden)
    x2 = x1 + f_out
    return x2, {
        "ln1": a_in[0], "q": qh[0], "k": kh[0], "v": vh[0], "scores": scores[0], "attn": weights[0],
        "heads": heads[0], "attn_out": attn_out[0], "after_attn": x1[0], "ln2": f_in[0],
        "ff_hidden": f_hidden[0], "ff_out": f_out[0], "out": x2[0],
    }


NPY_TEST = REPO / "Data/DMSTrack/V2V4Real/official_models" / SPLIT_DIR["test"] / "npy"
LENGTH_EDGES = [(1, 2), (0, 3), (5, 6), (4, 7)]  # the four edges along the car's length (opencood order)


def yaw_two_ways(c):
    """c [N, 8, 3] corners -> (vector-average yaw used by us, angle-average yaw used by opencood), radians."""
    d = sum(c[:, a, :2] - c[:, b, :2] for a, b in LENGTH_EDGES)
    ours = np.arctan2(d[:, 1], d[:, 0])
    opencood = np.mean([np.arctan2(c[:, a, 1] - c[:, b, 1], c[:, a, 0] - c[:, b, 0]) for a, b in LENGTH_EDGES], 0)
    return ours, opencood


def raw_corners(sample, t):
    """Frame-t corners of the sample's boxes, straight from the detector files.

    Stored boxes at frame t are in the ego(t) frame, which is the asker frame only when the
    asker is the ego car; other askers get no corners (the page then hides the worked example).
    """
    if sample["asker"] != "ego":
        return None
    out = []
    for cav in CAVS:
        c = np.load(NPY_TEST / cav / f"{t:04d}_pred.npy").astype(np.float64)
        out += list(c)
    centers = np.array([cc[[0, 3, 5, 6]].mean(0)[:2] for cc in out])
    res = {}
    for d in sample["dets"]:
        if d["frame"] != 1:
            continue
        k = int(np.argmin(np.linalg.norm(centers - np.array(d["box"][:2]), axis=1)))
        if np.linalg.norm(centers[k] - np.array(d["box"][:2])) < 0.05:
            res[d["slot"]] = np.round(out[k], 3).tolist()
    return res


def raw_poses(sample):
    """4x4 lidar poses (this frame -> world) of both cars at t-1 and t, plus the full 3D result.

    The page redoes the transform in 2D; `check` is the exact 4x4 result inv(P_ego(t)) @ P_car(t')
    so the page can show that the 2D version matches.
    """
    t = sample["t"]
    t_prev = t - 1 if sample["has_prev"] else t
    asker = "ego" if sample["asker"] == "ego" else "1"
    other = "1" if asker == "ego" else "ego"
    P = lambda cav, tt: np.load(NPY_TEST / cav / f"{tt:04d}_lidar_pose.npy").astype(np.float64)  # noqa: E731
    ref = P("ego", t)
    out = {"t": t, "t_prev": t_prev, "asker": asker, "other": other}
    for role, cav in (("asker", asker), ("other", other)):
        for key, tt in (("prev", t_prev), ("cur", t)):
            M = np.linalg.inv(ref) @ P(cav, tt)
            out[f"{role}_{key}"] = {"pose": np.round(P(cav, tt), 6).tolist(),
                                    "check": [round(float(M[0, 3]), 4), round(float(M[1, 3]), 4),
                                              round(float(np.arctan2(M[1, 0], M[0, 0])), 5)]}
    return out


def yaw_stats():
    """Compare the two yaw formulas on every test-split detection."""
    ours, oc = [], []
    for cav in CAVS:
        for f in sorted((NPY_TEST / cav).glob("*_pred.npy")):
            c = np.load(f).astype(np.float64).reshape(-1, 8, 3)
            if len(c):
                a, b = yaw_two_ways(c)
                ours.append(a), oc.append(b)
    ours, oc = np.concatenate(ours), np.concatenate(oc)
    diff = np.abs(np.angle(np.exp(1j * (ours - oc))))  # wrapped difference
    return {"boxes": int(len(ours)), "differ_01": int((diff > 0.1).sum()), "near_pi": int((np.abs(ours) > 3.0).sum()),
            "max_diff": round(float(diff.max()), 3)}


@torch.no_grad()
def export_sample(model, ds, idx, title):
    raw = one_batch(ds, idx)
    mb = prepare_batch(raw, "cpu")
    enc, lab, ho = mb.encoder, mb.labels, mb.head_only
    emb = model.encoder.embed
    c = emb.cfg

    # ---------------- step 0: raw input (asker frame) ----------------
    mask = enc["det_mask"][0].clone()
    has_prev = bool(enc["has_prev"][0])
    mask[0] &= has_prev
    n = int(mask.any(0).nonzero().max()) + 1  # per-frame slots used (batch of one)
    boxes = enc["det_boxes"][0, :, :n]
    src = enc["det_source"][0, :, :n]
    asker_id = int(enc["asker_id"][0])
    dets = []
    for f in range(2):
        for j in range(n):
            if not mask[f, j]:
                continue
            dets.append({"frame": f, "slot": j, "box": tolist(boxes[f, j], 3),
                         "score": round(float(enc["det_score"][0, f, j]), 3),
                         "by_asker": int(src[f, j]) == asker_id, "source": int(src[f, j])})

    # ---------------- step 1: tokens ----------------
    yaw = boxes[..., 6:7]
    feats = torch.cat([boxes[..., :2] * c.pos_scale, boxes[..., 2:6] * c.size_scale,
                       torch.sin(yaw), torch.cos(yaw), enc["det_score"][0, :, :n, None]], -1)  # [2, n, 9]
    det_h, det_o = mlp_steps(emb.det_mlp, feats)
    by_asker = (src == asker_id).long()
    frame_e = emb.frame_emb.weight  # [2, D]
    tokens_info = []

    prev = torch.cat([enc["asker_state"][0, 0, :2] * c.pos_scale, torch.sin(enc["asker_state"][0, 0, 2:3]),
                      torch.cos(enc["asker_state"][0, 0, 2:3])]) * float(has_prev)
    asker_in = torch.cat([prev, torch.tensor([float(has_prev)])])
    a_h, a_o = mlp_steps(emb.asker_mlp, asker_in)
    a_ids = emb.asker_id_emb.weight[asker_id]
    a_type = emb.type_emb.weight[0]
    tokens_info.append({"kind": "asker", "label": "Asker (" + ("CAV_EGO" if asker_id == 0 else "CAV_1") + ")",
                        "names": ["prev x/50", "prev y/50", "prev sin", "prev cos", "has_prev"],
                        "input": tolist(asker_in), "hidden": tolist(a_h, 2), "mlp_out": tolist(a_o, 2),
                        "adds": [["asker id embedding (" + ("CAV_EGO" if asker_id == 0 else "CAV_1") + ")",
                                  f"asker_id:{asker_id}"], ["type embedding (asker)", "type:0"]],
                        "valid": True})
    cs = enc["other_cav_state"][0]
    cav_in = torch.cat([torch.cat([cs[f, :2] * c.pos_scale, torch.sin(cs[f, 2:3]), torch.cos(cs[f, 2:3])])
                        for f in range(2)])
    cv_h, cv_o = mlp_steps(emb.cav_mlp, cav_in)
    tokens_info.append({"kind": "cav", "label": "Other CAV (" + ("CAV_1" if asker_id == 0 else "CAV_EGO") + ")",
                        "names": ["t-1 x/50", "t-1 y/50", "t-1 sin", "t-1 cos", "t x/50", "t y/50", "t sin", "t cos"],
                        "input": tolist(cav_in), "hidden": tolist(cv_h, 2), "mlp_out": tolist(cv_o, 2),
                        "adds": [["type embedding (other CAV)", "type:1"]],
                        "valid": bool(enc["other_cav_valid"][0])})
    det_names = ["x/50", "y/50", "z/5", "l/5", "w/5", "h/5", "sin yaw", "cos yaw", "score"]
    for f in range(2):
        for j in range(n):
            tokens_info.append({
                "kind": "det", "frame": f, "slot": j, "label": f"{'t-1' if f == 0 else 't'} box {j}",
                "names": det_names, "input": tolist(feats[f, j]), "hidden": tolist(det_h[f, j], 2),
                "mlp_out": tolist(det_o[f, j], 2),
                "adds": [[f"frame embedding ({'t-1' if f == 0 else 't'})", f"frame:{f}"],
                         ["by-asker embedding (" + ("seen by the asker" if by_asker[f, j] else "seen by the other CAV")
                          + ")", f"by_asker:{int(by_asker[f, j])}"],
                         ["type embedding (box)", "type:2"]],
                "valid": bool(mask[f, j]), "by_asker": bool(by_asker[f, j])})

    tokens, valid, n_chk = emb(enc)
    assert n_chk == n, (n_chk, n)
    for t, info in zip(tokens[0], tokens_info):
        info["token"] = tolist(t, 2)

    # ---------------- step 2: Transformer ----------------
    x = tokens
    pad = ~valid[0]
    layers = []
    for layer in model.encoder.backbone.layers:
        x, info = manual_layer(layer, x, pad)
        layers.append(info)
    final = model.encoder.out_norm(x)[0]
    ref = model.encoder.out_norm(model.encoder.backbone(tokens, src_key_padding_mask=~valid))[0]
    err = float((final - ref)[~pad].abs().max())
    assert err < 1e-4, f"manual Transformer differs from PyTorch by {err}"

    def lay(info):
        # Scores and per-head outputs are left out (the page recomputes them from q, k, v and attn).
        keep = ("ln1", "q", "k", "v", "attn_out", "after_attn", "ln2", "ff_hidden", "ff_out", "out")
        return {k: tolist(info[k], 3 if k in ("q", "k") else 2) for k in keep} | {"attn": tolist(info["attn"], 4)}

    # ---------------- step 3: heads (test-time graph) ----------------
    out = model(mb)  # eval mode: own answers as context
    vmask = out["det_valid"][0][:n]
    sig = lambda k: tolist(torch.sigmoid(out[k][0][:n]), 3)  # noqa: E731
    heads = {
        "q1": sig("q1_logit"), "q2": sig("q2_logit"), "q3": sig("q3_logit"), "q4": sig("q4_logit"),
        "ctx_q1": tolist(out["ctx_q1"][0][:n]), "ctx_q2": tolist(out["ctx_q2"][0][:n]),
        "ctx_q3": tolist(out["ctx_q3"][0][:n]), "ctx_q4": tolist(out["ctx_q4"][0][:n]),
        "q5_motion": tolist(out["q5_motion_logits"][0][:n].softmax(-1), 3),
        "q5_future": tolist(out["q5_future"][0][:n], 2),
        "q7_motion": tolist(out["q7_motion_logits"][0][:n].softmax(-1), 3),
        "q7_future": tolist(out["q7_future"][0][:n], 2),
        "q6_notable": round(float(torch.sigmoid(out["q6_notable_logit"][0])), 3),
        "q6_motion": tolist(out["q6_motion_logits"][0].softmax(-1), 3),
        "q6_future": tolist(out["q6_future"][0], 2),
        "q8_speed": tolist(out["q8_speed_logits"][0].softmax(-1), 3),
        "q8_steer": tolist(out["q8_steer_logits"][0].softmax(-1), 3),
        "q9": tolist(out["q9_traj"][0], 2),
    }
    labels = {
        "det_q1": tolist(lab["det_q1"][0][:n]), "det_q2": tolist(lab["det_q2"][0][:n]),
        "det_q3": tolist(lab["det_q3"][0][:n]), "det_q4": tolist(lab["det_q4"][0][:n]),
        "det_q5": tolist(lab["det_q5"][0][:n]), "det_q5_motion": tolist(lab["det_q5_motion"][0][:n]),
        "det_q5_future": tolist(lab["det_q5_future_3s"][0][:n], 2),
        "det_q7": tolist(lab["det_q7"][0][:n]), "det_q7_motion": tolist(lab["det_q7_motion"][0][:n]),
        "det_q7_future": tolist(lab["det_q7_future_3s"][0][:n], 2),
        "q6_notable": int(lab["q6"]["notable"][0]), "q6_motion": int(lab["q6"]["motion"][0]),
        "q6_future": tolist(lab["q6"]["future_3s"][0], 2),
        "q8_speed": int(lab["q8"]["speed"][0]), "q8_steer": int(lab["q8"]["steer"][0]),
        "q9": tolist(lab["q9"]["traj"][0], 2),
        "objects": {q: {"pos": tolist(lab[q]["pos"][0], 2), "valid": tolist(lab[q]["valid"][0])}
                    for q in ("q1", "q2", "q3", "q4", "q5", "q7")},
    }

    # ---------------- step 4: losses ----------------
    test_losses = model.compute_loss(out, mb)
    tf_out = model(mb, use_gt_context=True)  # teacher forcing (training-time context), dropout off
    tf_losses = model.compute_loss(tf_out, mb)
    lossd = lambda L: {k: round(L[f"loss_{k}"].item(), 4) for k in NODES if f"loss_{k}" in L} | {  # noqa: E731
        "total": round(L["loss"].item(), 4)}
    # Per-detection BCE of Q4 (test mode), for the worked example.
    bce4 = F.binary_cross_entropy_with_logits(out["q4_logit"][0][:n], lab["det_q4"][0][:n].float(), reduction="none")

    return {
        "index": idx, "title": title, "scenario": int(raw["meta"]["scenario"][0]), "t": int(raw["meta"]["t"][0]),
        "asker": raw["meta"]["asker"][0], "n": n, "has_prev": has_prev,
        "asker_prev": tolist(enc["asker_state"][0, 0], 3), "other_cav": tolist(cs, 3),
        "other_cav_valid": bool(enc["other_cav_valid"][0]),
        "own_plan": tolist(ho["own_plan"][0], 2), "other_cav_plan": tolist(ho["other_cav_plan"][0], 2),
        "dets": dets, "tokens": tokens_info, "valid": tolist(valid[0]),
        "layers": [lay(i) for i in layers], "final": tolist(final, 2), "check_err": err,
        "heads": heads, "labels": labels, "det_valid_t": tolist(vmask),
        "losses_test": lossd(test_losses), "losses_tf": lossd(tf_losses), "bce_q4": tolist(bce4, 4),
        "l2": round(float(official_l2(out["q9_traj"], lab["q9"]["traj"])), 3),
    }


def param_counts(model):
    def cnt(m):
        return sum(p.numel() for p in m.parameters())
    e = model.encoder
    groups = {
        "token MLPs + embeddings": cnt(e.embed),
        "Transformer layer 1": cnt(e.backbone.layers[0]),
        "Transformer layer 2": cnt(e.backbone.layers[1]),
        "Transformer layer 3": cnt(e.backbone.layers[2]),
        "final LayerNorm": cnt(e.out_norm),
    }
    heads = {k: cnt(getattr(model, k)) for k in ("plan_embed", "q1_head", "q2_head", "q3_head", "q4_head", "q5_head",
                                                 "cav_plan_embed", "q6_head", "q7_head", "q8_embed", "q8_plan_embed",
                                                 "q8_head", "q9_head")}
    return {"encoder": groups, "heads": heads, "total": cnt(model)}


@torch.no_grad()
def test_results(model):
    ds = TorchSmallGoT("test")
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    rows = []
    for batch in loader:
        mb = prepare_batch(batch, "cpu")
        out = model(mb)
        l2 = official_l2(out["q9_traj"], mb.labels["q9"]["traj"])
        sp = out["q8_speed_logits"].argmax(-1) == mb.labels["q8"]["speed"]
        st = out["q8_steer_logits"].argmax(-1) == mb.labels["q8"]["steer"]
        for i in range(mb.batch_size):
            rows.append([int(batch["meta"]["scenario"][i]), round(float(l2[i]), 3), int(sp[i]), int(st[i]),
                         int(batch["meta"]["asker"][i] == "ego")])
    metrics = {}
    for model_name in ("s1", "s3"):
        for seed in range(3):
            p = REPO / "results" / model_name / f"seed{seed}" / "test_metrics.json"
            if p.exists():
                metrics[f"{model_name}_seed{seed}"] = json.loads(p.read_text())
    return {"rows": rows, "metrics": metrics}


def curves():
    out = {}
    for model_name in ("s3", "s1"):
        for seed in range(3):
            p = REPO / "results" / model_name / f"seed{seed}" / "metrics.jsonl"
            if p.exists():
                out[f"{model_name}_seed{seed}"] = [json.loads(line) for line in p.read_text().splitlines() if line]
    return out


def main() -> None:
    model = build_model("s3")
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    ds = TorchSmallGoT("test")
    index = []
    for k, (idx, title) in enumerate(SAMPLES):
        s = export_sample(model, ds, idx, title)
        s["corners"] = raw_corners(s, s["t"])
        s["poses"] = raw_poses(s)
        print(f"sample {idx}: n={s['n']}  tokens={len(s['tokens'])}  manual-vs-PyTorch max diff {s['check_err']:.2e}"
              f"  Q9 L2 {s['l2']}")
        write_js(f"sample_{k}", f"SAMPLE_{k}", s)  # one file per sample, loaded on demand by the page
        index.append({"file": f"sample_{k}", "var": f"SAMPLE_{k}", "index": idx, "title": title,
                      "scenario": s["scenario"], "t": s["t"], "asker": s["asker"], "n": s["n"]})
    emb = model.encoder.embed
    tables = {"asker_id": emb.asker_id_emb.weight, "type": emb.type_emb.weight, "frame": emb.frame_emb.weight,
              "by_asker": emb.by_asker_emb.weight}
    meta = {"motion": MOTION, "speed": SPEED, "steer": STEER, "params": param_counts(model),
            "config": json.loads((CHECKPOINT.parent / "config.json").read_text()),
            "yaw_stats": yaw_stats(),
            "head_dims": {f"q{i}": [lin[0].in_features] + [l.out_features for l in lin]
                          for i in range(1, 10)
                          for lin in [[m for m in getattr(model, f"q{i}_head") if isinstance(m, torch.nn.Linear)]]},
            "mlps": {name: {"W1": tolist(m[0].weight, 3), "b1": tolist(m[0].bias, 3),
                            "W2": tolist(m[3].weight, 3), "b2": tolist(m[3].bias, 3)}
                     for name, m in (("det", emb.det_mlp), ("asker", emb.asker_mlp), ("cav", emb.cav_mlp))},
            "embeddings": {f"{name}:{i}": tolist(w[i], 3) for name, w in tables.items() for i in range(w.shape[0])}}
    write_js("meta", "META", {"meta": meta, "samples": index})
    write_js("curves", "CURVES", curves())
    write_js("test", "TEST", test_results(model))
    print("wrote visualization/data/{meta,sample_*,curves,test}.js")


if __name__ == "__main__":
    main()
