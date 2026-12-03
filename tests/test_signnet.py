import numpy as np
import pytest

from signnet.landmarks import FEATURES, normalize
from signnet.model import augment
from signnet.translator import text_to_sign
from signnet.vocabulary import LABELS, sign_image_path, tokenize

RNG = np.random.default_rng(0)
HAND = RNG.uniform(100, 400, size=(21, 2))


def test_normalize_ignores_position_and_size():
    base = normalize(HAND)
    moved = normalize(HAND + [250, -80])
    bigger = normalize((HAND - HAND[0]) * 3 + HAND[0])
    assert base.shape == (FEATURES,)
    np.testing.assert_allclose(base, moved, atol=1e-5)
    np.testing.assert_allclose(base, bigger, atol=1e-5)
    assert np.abs(base).max() == pytest.approx(1.0)
    assert base[:2].tolist() == [0.0, 0.0]


def test_normalize_mirrors_left_hands():
    flipped = HAND.copy()
    flipped[:, 0] = 1000 - flipped[:, 0]
    np.testing.assert_allclose(normalize(HAND), normalize(flipped, mirror=True), atol=1e-5)


def test_augment_keeps_features_normalised():
    x = np.stack([normalize(HAND), normalize(HAND[::-1])])
    out = augment(x, np.random.default_rng(1), copies=4)
    assert out.shape == (8, FEATURES)
    assert np.allclose(out[:, :2], 0)
    assert np.allclose(np.abs(out).max(axis=1), 1)


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("How can I help you?", ["how", "can", "I", "help", "you"]),
        ("Thank you!", ["thank-you"]),
        ("thanks, yeah", ["thank-you", "yes"]),
        ("I want an apple", ["I", "want", None, "apple"]),
    ],
)
def test_tokenize(sentence, expected):
    assert [label for _, label in tokenize(sentence)] == expected


def test_every_sign_has_an_image():
    for label in LABELS:
        assert sign_image_path(label).exists(), label


def test_text_to_sign_marks_unknown_words():
    cards = text_to_sign("I love pizza")
    assert [(c.word, c.label) for c in cards] == [("i", "I"), ("love", "love"), ("pizza", None)]
    assert cards[2].image_path is None


def test_geometric_features():
    from signnet.classifier import geometric_features

    x = np.stack([normalize(HAND), normalize(HAND * 2 + 7)])
    f = geometric_features(x)
    assert f.shape == (2, 42 + 210)
    np.testing.assert_allclose(f[0], f[1], atol=1e-5)
    assert np.isclose(f[:, 42:].max(axis=1), 1).all()


def test_shipped_model_recognises_training_samples():
    from signnet.translator import SignToText

    data = np.load("data/landmarks.npz")
    translator = SignToText()
    hits = sum(translator.classify(x)[0] == LABELS[y] for x, y in zip(data["X"][::10], data["y"][::10]))
    assert hits / len(data["X"][::10]) > 0.9
