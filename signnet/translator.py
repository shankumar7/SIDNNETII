"""Both translation directions, independent of any user interface."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vocabulary import LABELS, ROOT, sign_image_path, tokenize

DEFAULT_MODEL = ROOT / "models" / "sign_to_text.joblib"


@dataclass
class Prediction:
    label: str | None
    confidence: float
    added_word: str | None = None


@dataclass
class SignToText:
    """Classifies hand landmarks and turns a stream of frames into a sentence.

    A word is added to the sentence once it has been the top prediction in
    ``hold`` of the last ``window`` frames with at least ``min_confidence``,
    so a sign held in front of the camera is written once, not every frame.
    """

    model_path: Path = DEFAULT_MODEL
    window: int = 10
    hold: int = 6
    min_confidence: float = 0.55
    words: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        import joblib

        self._model = joblib.load(self.model_path)
        self._recent: deque[str | None] = deque(maxlen=self.window)
        self._missing = 0

    def classify(self, features: np.ndarray) -> tuple[str, float, np.ndarray]:
        x = features.reshape(1, -1)
        best = int(self._model.predict(x)[0])
        probs = self._model.predict_proba(x)[0]
        return LABELS[best], float(probs[best]), probs

    def update(self, features: np.ndarray | None) -> Prediction:
        """Feed one frame's features (None when no hand is visible)."""
        if features is None:
            self._missing += 1
            if self._missing >= self.window:
                self._recent.clear()
            return Prediction(None, 0.0)

        self._missing = 0
        label, confidence, _ = self.classify(features)
        self._recent.append(label if confidence >= self.min_confidence else None)

        added = None
        top, count = Counter(self._recent).most_common(1)[0]
        if top is not None and count >= self.hold and (not self.words or self.words[-1] != top):
            self.words.append(top)
            added = top
            self._recent.clear()
        return Prediction(label, confidence, added)

    @property
    def sentence(self) -> str:
        return " ".join(w.replace("-", " ") for w in self.words)

    def reset(self) -> None:
        self.words.clear()
        self._recent.clear()


@dataclass
class SignCard:
    word: str
    label: str | None

    @property
    def image_path(self) -> Path | None:
        return sign_image_path(self.label) if self.label else None


def text_to_sign(sentence: str) -> list[SignCard]:
    """Translate a sentence into the sequence of signs to show."""
    return [SignCard(word, label) for word, label in tokenize(sentence)]


def render_strip(cards: list[SignCard], card_size: int = 220, columns: int = 6):
    """Draw the sign sequence as one image: a grid of captioned cards."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    pad, caption = 12, 34
    rows = max(1, -(-len(cards) // columns))
    cols = min(columns, max(1, len(cards)))
    width = pad + cols * (card_size + pad)
    height = pad + rows * (card_size + caption + pad)
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=18)
        small = ImageFont.load_default(size=13)
    except TypeError:  # Pillow < 10.1
        font = small = ImageFont.load_default()

    for i, card in enumerate(cards):
        x = pad + (i % columns) * (card_size + pad)
        y = pad + (i // columns) * (card_size + caption + pad)
        if card.image_path:
            tile = ImageOps.fit(Image.open(card.image_path).convert("RGB"), (card_size, card_size))
            canvas.paste(tile, (x, y))
            text, color = card.label.replace("-", " "), (17, 24, 39)
        else:
            draw.rectangle([x, y, x + card_size, y + card_size], fill=(235, 236, 240))
            draw.text((x + card_size / 2, y + card_size / 2), "no sign", fill=(140, 144, 155),
                      font=small, anchor="mm")
            text, color = card.word, (140, 144, 155)
        draw.text((x + card_size / 2, y + card_size + caption / 2), text, fill=color, font=font, anchor="mm")
    return canvas
