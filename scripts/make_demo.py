"""Create the README demo images without opening the app.

    python scripts/make_demo.py

Writes docs/images/sign_to_text.gif (the sample video with live predictions)
and docs/images/text_to_sign.png (a sentence rendered as signs).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signnet.body import BodyTracker  # noqa: E402
from signnet.landmarks import draw_hand  # noqa: E402
from signnet.translator import SignToText, render_strip, text_to_sign  # noqa: E402
from signnet.vocabulary import ROOT  # noqa: E402

OUT = ROOT / "docs" / "images"


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def annotate(frame_bgr: np.ndarray, label: str | None, confidence: float, sentence: str) -> Image.Image:
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGB")
    w, h = image.size
    panel = Image.new("RGB", (w, h + 92), (17, 24, 39))
    panel.paste(image, (0, 0))
    draw = ImageDraw.Draw(panel)
    if label:
        draw.text((16, h + 12), label.replace("-", " "), fill="white", font=font(30))
        draw.text((w - 16, h + 20), f"{confidence:.0%}", fill=(165, 243, 252), font=font(20), anchor="ra")
    else:
        draw.text((16, h + 16), "no hand", fill=(107, 114, 128), font=font(24))
    draw.text((16, h + 60), sentence or " ", fill=(156, 163, 175), font=font(18))
    return panel


def sign_to_text_gif() -> None:
    translator = SignToText(window=1, hold=1, min_confidence=0.0)
    capture = cv2.VideoCapture(str(ROOT / "data" / "sample_video.mp4"))
    frames = []
    with BodyTracker(static_images=True, min_confidence=0.3) as tracker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            hit = tracker.detect(frame)
            result = translator.update(hit[0] if hit else None)
            if hit:  # the demo shows only frames where a hand was found
                draw_hand(frame, hit[1])
                frames.append(annotate(frame, result.label, result.confidence, translator.sentence))
            print(f"frame {len(frames):2d}: {result.label or '-':>10} {result.confidence:.2f}")
    frames = [f.resize((360, int(360 * f.height / f.width)), Image.LANCZOS) for f in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT / "sign_to_text.gif", save_all=True, append_images=frames[1:], duration=900, loop=0,
                   optimize=True)


def text_to_sign_png() -> None:
    render_strip(text_to_sign("How can I help you?"), card_size=200, columns=3).save(OUT / "text_to_sign.png")


if __name__ == "__main__":
    text_to_sign_png()
    sign_to_text_gif()
    print(f"Saved demo images to {OUT.relative_to(ROOT)}")
