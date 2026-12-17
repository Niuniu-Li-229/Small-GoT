# S3 model visualization

An interactive page that walks one real test sample (the report example: test scenario 0, frame 21, asker CAV_EGO) through the trained S3 model (Small-GoT), step by step.
It covers the raw boxes, the tokens, the 3 Transformer layers, the 9 GoT heads and the losses.
It also shows how the model fits during training and how it scores on the test set.

**Open it:** open `index.html` in a browser (right-click → Open With → Chrome/Safari; double-clicking may open it in VS Code instead). It needs no server or internet connection. The top-right button switches the page between Chinese and English.

Every step is written in one notation (column vectors, z^[l] = W^[l] a^[l-1] + b^[l], a^[l] = g(z^[l]), ŷ vs. y, with the shape of each term written under it) and worked out with one real sample's numbers. Implementation details (4×4 pose matrices, the yaw/sin-cos demo, LayerNorm, residual connections, multiple heads, AdamW, the learning-rate schedule, test mode vs. teacher forcing) are in "更多细节 / More detail" sections that open on click. Every tab is bilingual (中文 / English button at the top right).

| Tab | What it shows | Data source |
|---|---|---|
| 总览 (overview) | The task, the research question and the answer (S3 vs. S1 at the same size); the notation; the whole pipeline as 7 blocks (input x → token network → Transformer → nine heads → loss → training → testing), each with its equation and an "Open →" button; the main results table (S0 / S1 / S3: parameters, Q9 L2, collision rate) | `report/` results, everything below |
| 0 原始数据 (raw data) | Top view of the detection boxes, poses and plans for one sample; how the real 4×4 lidar poses are moved from world coordinates into the asker's frame at time t (shift, then rotate), checked against the exact 4×4 result | test split (`*_lidar_pose.npy`), asker frame |
| 1 变成 Token (tokens) | Each token's 9/5/8 input numbers → MLP hidden layer → MLP output → + embeddings = 128-number token; the small MLP written out (W1, b1, W2, b2) with its real weights, a clickable network diagram and one neuron's computation (weighted sum, GELU, its share of the output); the full T×128 token table; the heading angle: yaw computed from the detector's real 8 corners, and an interactive demo of why the model gets sin/cos and why vectors are averaged instead of angles | `results/s3/seed0/best.pt`, detector `*_pred.npy` files |
| 2 Transformer | A step-through of one layer (Back/Next/Play) with the real matrix at every step and the shapes of the weight matrices; one query's scores → softmax weights → weighted mix of the V rows; the top 3 attended tokens in every layer × head; then, for each layer and head: attention weights; one attention weight worked out by hand (q·k/√32, softmax); one token followed through LayerNorm, attention, residual and feed-forward | same checkpoint, recomputed by hand and checked against PyTorch (max difference < 3e-6) |
| 3 九个头 (GoT) | A Q1→Q9 step-through (Back/Next/Play): each head's question, the model's answer and the label's answer in words, with ✔/✘ on the graph; what each head reads (its input pieces, sizes checked against the checkpoint) and outputs; the answer on the top view; then each node's details | same |
| 4 损失 (losses) | The three losses: binary cross-entropy drawn as the −ln ŷ / −ln(1−ŷ) curves with Q2's 11 boxes on them; Q8's multi-class cross-entropy expanded term by term (ŷ vs. one-hot y); Q9's L2 distance; the total loss as a sum of the nine terms | same |
| 5 训练与拟合 (training and fitting) | The three things training needs (parameters, loss, gradient descent with back-propagation); (a) the real training logs `results/s3/seed*/metrics.jsonl`; (b) a replay of a retraining run with the same settings, with snapshots of the model's answers during training | `data/training.js` |
| 6 测试 (test) | The whole test split (not just the one sample): per-sample Q9 L2, the mean per scenario, and S1 vs. S3 `test_metrics.json` | same checkpoint + `results/` |

## Narrated video tour

`video/make_video.py` builds a ~3-minute narrated tour with burned-in subtitles, in Chinese or English. It uses only built-in tools: headless Chrome for the screenshots, macOS `say` for a machine voice, and Swift/AVFoundation (`video/make_video.swift`) for the mp4. Pillow draws the subtitles. The narration text is the `SCENES` list. From the repository root:

```bash
python3 visualization/video/make_video.py --lang zh                  # -> video/smallgot_viz_tour_zh.mp4 (machine voice)
python3 visualization/video/make_video.py --lang en                  # -> video/smallgot_viz_tour_en.mp4 (machine voice, a draft)
python3 visualization/video/make_video.py --lang en --script         # -> video/script_en.md, the text to read
python3 visualization/video/make_video.py --lang en --voice-dir visualization/video/voice_en
                                                                     # -> video/smallgot_viz_tour_en_myvoice.mp4
```

With `--voice-dir`, scene N uses your recording `sceneNN.m4a` (or `.wav` / `.aiff` / `.mp3`), and each scene lasts as long as its recording. Any scene without a recording uses the machine voice.

The page also accepts deep links, which the video script uses to frame its screenshots. For example, `index.html#tab=heads&node=q2&card=1&lang=en` opens the heads tab at Q2, starting from the second card. `step=N` picks a step of the Transformer step-through.

## Regenerating the data (from the repository root)

```bash
conda run -n smallgot python -m visualization.export_data                  # ~15 s, writes data/meta.js, sample_*.js, curves.js, test.js
conda run -n smallgot python -m visualization.train_snapshots --epochs 40  # ~25 min on the M4 GPU (MPS), writes data/training.js
```

The sample is set in `common.py` (`SAMPLES`). `train_snapshots.py` does not change `results/` or `runs/`.
MPS training cannot be reproduced bit for bit, so the replay curves are close to the logged run but not identical to it.
