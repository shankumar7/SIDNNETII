"""The signs SignNet II understands, and how English words map onto them."""

from __future__ import annotations

import re
from pathlib import Path

# Class order used by the trained model. Do not reorder without retraining.
LABELS: list[str] = [
    "I", "apple", "can", "get", "good", "have", "help", "how", "like",
    "love", "my", "no", "sorry", "thank-you", "want", "yes", "you", "your",
]

ROOT = Path(__file__).resolve().parent.parent
SIGN_IMAGE_DIR = ROOT / "assets" / "signs"

# Multi-word phrases are matched before single words.
_PHRASES: dict[str, str] = {
    "thank you": "thank-you",
    "thanks a lot": "thank-you",
}

# Spellings and close variants that should use an existing sign.
_ALIASES: dict[str, str] = {
    "i": "I",
    "i'm": "I",
    "thanks": "thank-you",
    "thankyou": "thank-you",
    "thank-you": "thank-you",
    "yeah": "yes",
    "yep": "yes",
    "nope": "no",
    "apples": "apple",
    "helps": "help",
    "helping": "help",
    "likes": "like",
    "loves": "love",
    "wants": "want",
    "has": "have",
    "gets": "get",
    "u": "you",
    "ur": "your",
}

_LOOKUP = {label.lower(): label for label in LABELS} | _ALIASES
_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")


def tokenize(sentence: str) -> list[tuple[str, str | None]]:
    """Split a sentence into (word, sign label) pairs.

    The label is ``None`` when the word has no sign in the vocabulary.
    """
    text = sentence.lower()
    for phrase, label in _PHRASES.items():
        text = re.sub(rf"\b{re.escape(phrase)}\b", label, text)
    return [(word, _LOOKUP.get(word)) for word in _WORD.findall(text)]


def sign_image_path(label: str) -> Path:
    if label not in LABELS:
        raise KeyError(f"No sign for {label!r}")
    return SIGN_IMAGE_DIR / f"{label}.jpg"
