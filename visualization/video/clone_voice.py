"""Generate the English narration in your own voice with F5-TTS (runs locally; nothing is uploaded).

Needs the separate conda env `voiceclone` (pip install f5-tts) and one short recording of your voice.

    # 1) record 8-12 s of clear speech reading REF_TEXT below, save it as visualization/video/my_voice_ref.m4a
    # 2) from the repository root:
    conda run -n voiceclone python visualization/video/clone_voice.py
    #    -> visualization/video/voice_en_clone/scene00.wav ... scene14.wav
    # 3) build the video with those clips:
    python3 visualization/video/make_video.py --lang en --voice-dir visualization/video/voice_en_clone

Options: --scenes 3 7 (only these scenes), --ref other.m4a, --speed 0.95 (slower), --seed 1 (another take).
The subtitles stay the exact text in make_video.py; only the spoken text is spelled out (1.78 -> "one point seven eight").
"""
from __future__ import annotations

import argparse
import ast
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF_TEXT = ("Hi, I'm working on Small-GoT, a small graph of thoughts model for cooperative driving. "
            "In this video I'll walk through our interactive visualization, from the raw boxes to the planned path.")

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    return int_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + int_words(n % 1000))


def num_words(m: re.Match) -> str:
    s = m.group(0).replace(",", "")
    if "." in s:
        a, b = s.split(".")
        return int_words(int(a)) + " point " + " ".join(ONES[int(c)] for c in b)
    return int_words(int(s))


SPOKEN = [  # whole words that a TTS model tends to misread
    (r"\bSmall-GoT\b", "Small G O T"), (r"\bV2V4Real\b", "V two V four Real"), (r"\bMLP\b", "M L P"),
    (r"\bGELU\b", "gee-loo"), (r"\bLayerNorm\b", "layer norm"), (r"\bS3\b", "S three"),
    (r"\bQ(\d)\b", lambda m: "Q " + ONES[int(m.group(1))]), (r"\bL2\b", "L two"),
]


def spoken(text: str) -> str:
    for pat, rep in SPOKEN:
        text = re.sub(pat, rep, text)
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", num_words, text)  # 3,446 / 1.78 / 38


def scenes() -> list[tuple]:
    """Read SCENES from make_video.py without importing it (this env does not need Pillow)."""
    tree = ast.parse((HERE / "make_video.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SCENES":
            return ast.literal_eval(node.value)
    raise SystemExit("SCENES not found in make_video.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=HERE / "my_voice_ref.m4a")
    ap.add_argument("--ref-text", default=REF_TEXT, help="exactly what you said in the reference recording")
    ap.add_argument("--out-dir", type=Path, default=HERE / "voice_en_clone")
    ap.add_argument("--scenes", type=int, nargs="*", help="only these scene numbers")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="only print the spoken text")
    a = ap.parse_args()
    todo = [(i, sc[2]) for i, sc in enumerate(scenes()) if not a.scenes or i in a.scenes]
    if a.dry_run:
        for i, t in todo:
            print(f"scene{i:02d}: {spoken(t)}")
        return
    if not a.ref.exists():
        raise SystemExit(f"record your reference clip first: {a.ref}")
    # F5-TTS reads wav most reliably; convert the m4a with the built-in afconvert (mono 24 kHz).
    ref_wav = Path(tempfile.mkdtemp()) / "ref.wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(a.ref), str(ref_wav)], check=True)
    from f5_tts.api import F5TTS  # imported late so --dry-run works without the model
    tts = F5TTS()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for i, text in todo:
        out = a.out_dir / f"scene{i:02d}.wav"
        tts.infer(ref_file=str(ref_wav), ref_text=a.ref_text, gen_text=spoken(text), file_wave=str(out),
                  speed=a.speed, seed=a.seed, remove_silence=False)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
