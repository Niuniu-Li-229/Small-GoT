"""Build a narrated ~3-minute tour of the visualization, in Chinese or English, with burned-in subtitles.

Only macOS built-ins are used: headless Google Chrome for the screenshots, `say` for a machine voice,
and Swift/AVFoundation (make_video.swift) to write the mp4. Pillow draws the subtitles and cross-fades.

From the repository root:

    python3 visualization/video/make_video.py --lang zh                 # Chinese, machine voice
    python3 visualization/video/make_video.py --lang en                 # English, machine voice (a draft)
    python3 visualization/video/make_video.py --lang en --script        # write script_en.md to read from
    python3 visualization/video/make_video.py --lang en --voice-dir visualization/video/voice_en
                                                                        # English, your own recordings

With --voice-dir, scene N uses the file sceneNN.m4a (or .wav / .aiff / .mp3) in that folder, e.g.
scene00.m4a ... scene14.m4a. Each scene lasts as long as its recording. A scene without a recording
falls back to the machine voice, so you can record a few scenes and check them first.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PAGE = (HERE.parent / "index.html").as_uri()
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VOICES = {"zh": ("Tingting", "205"), "en": ("Samantha", "185")}
W, H, FPS, FADE = 1920, 1080, 10, 0.5
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
AUDIO_EXT = (".m4a", ".wav", ".aiff", ".aif", ".mp3")

TITLE = {
    "zh": ("Small-GoT 可视化导览", "S3 模型：从原始数据、token、Transformer、九个头，到训练与测试"),
    "en": ("Small-GoT: a visual tour", "The S3 model: raw data, tokens, the Transformer, the nine heads, training and testing"),
}

# (deep link into the page or None for the title card, Chinese narration, English narration)
SCENES = [
    (None,
     "这是 Small-GoT 交互可视化的导览。页面上所有数字，都来自 V2V4Real 测试集里的一个真实样本，和我们训练好的 S3 模型。",
     "This is a quick tour of the Small-GoT visualization. Every number on the page comes from one real V2V4Real test sample and our trained S3 model."),
    ("tab=raw",
     "第 0 页是原始输入。模型看不到点云，只看到两辆车各自检测到的框，包括当前帧和上一帧。蓝色是提问车看到的，橙色是另一辆车看到的。",
     "Tab zero is the raw input. The model never sees the point cloud, only each car's detected boxes at two frames. Blue boxes come from the asker, orange ones from the other car."),
    ("tab=raw&card=4",
     "所有位置都先换到提问车 t 时刻的坐标系：先减去提问车的位置，再转掉它的朝向。比如提问车上一帧在负 1.78 米，意思是 0.1 秒前它在后方 1.78 米，车速大约每秒 17.8 米。",
     "Every position is moved into the asker's frame at time t: shift, then rotate. So the asker's previous pose, at minus 1.78 meters, means it drove 1.78 meters in 0.1 seconds."),
    ("tab=token&card=1",
     "第 1 页把每样东西变成一个 128 维的 token。检测框的 9 个数经过一个小 MLP，再加上帧、类型这些可学习的标签向量。这个样本一共有 24 个 token。",
     "Tab one turns everything into a token of 128 numbers: a small MLP, plus learned tags for frame and type. This sample has 24 tokens."),
    ("tab=token&card=3",
     "这个小 MLP 可以展开看。每个隐藏神经元先把输入加权求和，再经过 GELU 开关，最后把自己的图案写进输出。点任意一个神经元，就能看到用真实权重算出的每一步。",
     "Here the MLP is opened up. Each neuron takes a weighted sum, passes a GELU switch, and writes its pattern into the output. Click any neuron to see the real numbers."),
    ("tab=token&card=4",
     "朝向角由检测框的 4 条长边算出，再换成 sin 和 cos。因为 179 度和负 179 度其实只差 2 度，直接用角度，数值却差了 6 点多。",
     "Headings are given as sine and cosine, because 179 and minus 179 degrees are only 2 degrees apart, but as raw angles they differ by more than 6."),
    ("tab=tf&card=1&step=3",
     "第 2 页是三层 Transformer。逐步演示里，每个色块都是真实矩阵。先做 LayerNorm，再乘三个权重矩阵得到 Q、K、V。Q 像问题，K 像标签，V 是要交出去的内容。",
     "Tab two is the three-layer Transformer, step by step, with real matrices. Each token gets a query, a key and a value: a question, a label, and the content it hands over."),
    ("tab=tf&card=1&step=4",
     "Q 乘以 K 的转置，得到每一对 token 的匹配分数。softmax 之后，变成每行加起来等于 1 的注意力权重，再按权重把 V 混合起来。",
     "Queries times keys give match scores. Softmax turns each row into weights that add up to one, and the values are mixed by those weights."),
    ("tab=tf&card=2",
     "也可以只看一个 token：它问了谁，每个 token 分到多少权重，以及最后收集到了什么内容。",
     "You can also follow one token: whom it asks, and what it collects."),
    ("tab=tf&card=3",
     "这张总览显示，三层、四个头关注的对象各不相同。比如第 2 层的第 4 个头，把 81% 的注意力放在另一辆车上。",
     "Different heads attend to different things. Here, one head in layer 2 puts 81 percent of the asker's attention on the other car."),
    ("tab=heads&card=1&node=q2",
     "第 3 页里，九个头按思维图一问一答，每一步都有问题、模型的答案和标签。在这个样本里，模型漏掉了标签里的 4 个遮挡物，这是 Q1 到 Q8 里唯一答错的一题。",
     "In tab three, the nine heads answer one question at a time, following the graph of thoughts. In this sample, the model's only mistake from Q1 to Q8 is missing 4 occluders."),
    ("tab=heads&card=1&node=q9",
     "最后，Q9 只读场景摘要和 Q8 的速度、转向，给出未来 3 秒的 6 个航点。3 秒时偏差约 4.3 米，官方 L2 误差是 1.27 米。",
     "Q9 then reads the scene summary and Q8's speed and steering, and plans 6 waypoints over 3 seconds. The official L2 error here is 1.27 meters."),
    ("tab=loss",
     "第 4 页是损失。选框用二元交叉熵，类别用交叉熵，位置用 L2 距离。九个头的损失直接相加，就是训练要减小的总损失。",
     "Tab four is the loss: cross-entropy for boxes and classes, and L2 distance for positions. The nine losses are simply added up."),
    ("tab=train",
     "第 5 页是训练过程。训练损失一直下降，验证损失在大约 20 个 epoch 后基本持平。我们按验证集的 Q9 误差，选出第 38 个 epoch 的模型。",
     "Tab five is training. The validation loss levels off after about 20 epochs, and we keep the model from epoch 38, chosen by the validation Q9 error."),
    ("tab=test",
     "第 6 页是整个测试集，一共 3446 个样本。S3 的平均 L2 是 1.72 米，速度和转向的准确率分别是 93% 和 98.5%。页面可以切换中英文，欢迎自己点开探索。",
     "Tab six covers all 3,446 test samples. S3's mean L2 is 1.72 meters, with 93 percent speed and 98.5 percent steering accuracy. The page switches between English and Chinese, so feel free to explore it yourself."),
]


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def duration(path: Path) -> float:
    return float(re.search(r"estimated duration: ([\d.]+)", run(["afinfo", str(path)])).group(1))


def screenshot(link: str, lang: str, path: Path) -> None:
    run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1600,900",
         "--force-device-scale-factor=1.2", "--virtual-time-budget=4000", f"--screenshot={path}",
         f"{PAGE}#lang={lang}&{link}"])


def title_card(lang: str) -> Image.Image:
    im = Image.new("RGB", (W, H), "#f6f6f4")
    d = ImageDraw.Draw(im)
    big, small = TITLE[lang]
    d.text((W // 2, 430), big, font=ImageFont.truetype(FONT, 96), fill="#1f2328", anchor="mm")
    d.text((W // 2, 560), small, font=ImageFont.truetype(FONT, 42), fill="#555b63", anchor="mm")
    d.text((W // 2, 650), "visualization/index.html", font=ImageFont.truetype(FONT, 36), fill="#2a78d6", anchor="mm")
    return im


def chunks(text: str, lang: str) -> list[str]:
    """Subtitle pieces: split at sentence ends, then at commas / words if a piece is too long."""
    if lang == "zh":
        sents, parts_re, limit, join = r"[^。！？]+[。！？]?", r"[^，：；]+[，：；]?", 30, ""
    else:
        sents, parts_re, limit, join = None, r"[^,:;]+[,:;]?", 72, ""
    out = []
    # English: a sentence ends at . ? ! followed by a space, so decimals like 1.78 stay whole
    for sent in (re.findall(sents, text) if sents else re.split(r"(?<=[.?!])\s+", text)):
        sent = sent.strip()
        if len(sent) <= limit:
            out.append(sent)
            continue
        cur = ""
        for part in re.findall(parts_re, sent):
            if lang == "en" and len(part) > limit:  # a long clause: break between words
                for word in part.split(" "):
                    if cur and len(cur) + len(word) + 1 > limit:
                        out.append(cur.strip())
                        cur = ""
                    cur += word + " "
                continue
            if cur and len(cur) + len(part) > limit:
                out.append(cur.strip())
                cur = ""
            cur += part + join
        if cur.strip():
            out.append(cur.strip())
    return [c for c in out if c]


def with_subtitle(base: Image.Image, text: str, lang: str) -> Image.Image:
    im = base.copy().convert("RGBA")
    im.alpha_composite(Image.new("RGBA", (W, 120), (20, 22, 26, 200)), (0, H - 120))
    d = ImageDraw.Draw(im)
    shown = text.rstrip("。，") if lang == "zh" else text.rstrip(",")
    d.text((W // 2, H - 60), shown, font=ImageFont.truetype(FONT, 46 if lang == "zh" else 42), fill="white", anchor="mm")
    return im.convert("RGB")


def write_script(lang: str) -> Path:
    path = HERE / f"script_{lang}.md"
    col = 1 if lang == "zh" else 2
    lines = [f"# Narration script ({lang})", "",
             "Record one clip per scene and save it as the file name shown (any of .m4a / .wav / .aiff / .mp3),",
             f"all in one folder, e.g. `visualization/video/voice_{lang}/`. Leave about half a second of silence",
             "at the start and the end of each clip. The screen for each scene is the deep link shown.", ""]
    for i, sc in enumerate(SCENES):
        lines += [f"## scene{i:02d}  ·  {sc[0] or 'title card'}", "", sc[col], ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def find_recording(voice_dir: Path | None, i: int) -> Path | None:
    if not voice_dir:
        return None
    for ext in AUDIO_EXT:
        p = voice_dir / f"scene{i:02d}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--voice-dir", type=Path, help="folder with your recordings scene00.m4a, scene01.m4a, ...")
    ap.add_argument("--script", action="store_true", help="only write script_<lang>.md and stop")
    ap.add_argument("--out", type=Path, help="output mp4 (default: video/smallgot_viz_tour_<lang>[_myvoice].mp4)")
    a = ap.parse_args()
    if a.script:
        print(f"wrote {write_script(a.lang)}")
        return
    out = a.out or HERE / f"smallgot_viz_tour_{a.lang}{'_myvoice' if a.voice_dir else ''}.mp4"
    voice, rate = VOICES[a.lang]
    col = 1 if a.lang == "zh" else 2
    work = Path(tempfile.mkdtemp(prefix="smallgot_video_"))
    frames, audio, t, prev, machine = [], [], 0.0, None, []
    for i, sc in enumerate(SCENES):
        link, text = sc[0], sc[col]
        base = work / f"scene{i:02d}.png"
        if link is None:
            title_card(a.lang).save(base)
        else:
            screenshot(link, a.lang, base)
        img = Image.open(base).convert("RGB").resize((W, H))
        clip = find_recording(a.voice_dir, i)
        if clip is None:
            clip = work / f"scene{i:02d}.aiff"
            run(["say", "-v", voice, "-r", rate, "-o", str(clip), text])
            machine.append(i)
        dur = duration(clip)
        if prev is not None:  # cross-fade from the previous scene (no subtitle)
            n = int(FADE * FPS)
            for k in range(1, n + 1):
                p = work / f"fade{i:02d}_{k}.jpg"
                Image.blend(prev, img, k / (n + 1)).save(p, quality=92)
                frames.append((p, 1 / FPS))
            t += n / FPS
        lead, tail = 0.3, 0.6
        audio.append((clip, t + lead))
        p = work / f"scene{i:02d}_lead.jpg"
        img.save(p, quality=92)
        frames.append((p, lead))
        pieces = chunks(text, a.lang)
        total = sum(len(c) for c in pieces)
        for j, c in enumerate(pieces):  # subtitle timing: proportional to the length of each piece
            p = work / f"scene{i:02d}_sub{j}.jpg"
            with_subtitle(img, c, a.lang).save(p, quality=92)
            frames.append((p, dur * len(c) / total))
        p = work / f"scene{i:02d}_tail.jpg"
        img.save(p, quality=92)
        frames.append((p, tail))
        t += lead + dur + tail
        prev = img
        print(f"scene {i:2d}: {dur:5.1f} s  {'machine voice' if i in machine else clip.name:14s} {link}", flush=True)
    (work / "frames.txt").write_text("".join(f"{p}\t{d:.4f}\n" for p, d in frames))
    (work / "audio.txt").write_text("".join(f"{p}\t{s:.4f}\n" for p, s in audio))
    print(f"total {t:.1f} s; writing {out.name} …", flush=True)
    subprocess.run(["swift", str(HERE / "make_video.swift"), str(work / "frames.txt"), str(work / "audio.txt"), str(out), str(FPS)],
                   check=True, stderr=subprocess.DEVNULL)
    if a.voice_dir and machine:
        print(f"note: no recording found for scene(s) {', '.join(f'{i:02d}' for i in machine)}; used the machine voice there")
    print(f"wrote {out}  (work files in {work})")


if __name__ == "__main__":
    main()
