import numpy as np
import pytest

from signnet.augment import augment
from signnet.landmarks import FEATURES, normalize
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
    hits = sum(translator.classify(x)[0] == LABELS[y] for x, y in zip(data["X"][::10], data["y"][::10], strict=False))
    assert hits / len(data["X"][::10]) > 0.9


POSE = RNG.uniform(50, 600, size=(33, 2))


def test_body_features_ignore_where_the_signer_stands():
    from signnet.body import TOTAL, features_from_points

    other = HAND * 0.8 + [40, 30]
    base, _ = features_from_points(HAND, other, POSE)
    shift, zoom = np.array([120.0, -45.0]), 1.7
    moved, _ = features_from_points(HAND * zoom + shift, other * zoom + shift, POSE * zoom + shift)
    assert base.shape == (TOTAL,)
    np.testing.assert_allclose(base, moved, atol=1e-4)


def test_body_features_mirror_left_handed_signers():
    from signnet.body import features_from_points

    def flip(p):
        q = p.copy()
        q[:, 0] = 1000 - q[:, 0]
        return q

    pose = POSE.copy()
    flipped_pose = flip(pose)
    flipped_pose[[11, 12]] = flipped_pose[[12, 11]]  # left and right shoulders swap in a mirror
    right, _ = features_from_points(HAND, None, pose)
    left, _ = features_from_points(None, flip(HAND), flipped_pose)
    np.testing.assert_allclose(right, left, atol=1e-4)


def test_body_features_pick_the_larger_hand_and_mark_the_second():
    from signnet.body import features_from_points
    from signnet.landmarks import FEATURES

    small = (HAND - HAND[0]) * 0.3 + HAND[0]
    features, hand = features_from_points(small, HAND, POSE)
    np.testing.assert_allclose(hand, HAND)
    assert features[FEATURES + 8] == 1.0
    alone, _ = features_from_points(HAND, None, None)
    assert not alone[FEATURES:].any()
