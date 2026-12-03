"""The sign-to-text classifier the app ships with.

Input is one frame's features from ``signnet.body``: the signing hand's 42
normalised coordinates followed by body context (hand position relative to
the chest and face, and the second hand).

The hand shape is expanded with the 210 distances between every pair of
joints (scaled so the largest is 1). The distances capture hand shape
directly: how far apart the fingertips are and how curled each finger is.
After standardising, the 8 body-position features are up-weighted, because
otherwise a few position values would be drowned out by 252 shape values.
An RBF support vector machine classifies the result; on this small dataset it
generalises better than the neural models in ``signnet.model`` (see README).
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .landmarks import FEATURES, NUM_LANDMARKS

_ROWS, _COLS = np.triu_indices(NUM_LANDMARKS, 1)
SHAPE = FEATURES + len(_ROWS)     # 42 coordinates + 210 distances
BODY_POSITION = 8                 # see signnet.body.context_features
BODY_WEIGHT = 3.0                 # chosen from {1, 2, 3, 4} by grouped CV


def geometric_features(x: np.ndarray) -> np.ndarray:
    """(n, 42) normalised coordinates -> (n, 252) coordinates + joint distances."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, FEATURES)
    pts = x.reshape(-1, NUM_LANDMARKS, 2)
    dist = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)[:, _ROWS, _COLS]
    dist /= np.maximum(dist.max(axis=1, keepdims=True), 1e-9)
    return np.hstack([x, dist])


def expand(x: np.ndarray) -> np.ndarray:
    """(n, 42 + context) frame features -> hand shape with joint distances + context."""
    x = np.asarray(x, dtype=np.float32)
    x = x.reshape(len(x), -1) if x.ndim > 1 else x.reshape(1, -1)
    return np.hstack([geometric_features(x[:, :FEATURES]), x[:, FEATURES:]])


def weight_body(z: np.ndarray) -> np.ndarray:
    z = np.array(z, dtype=np.float32, copy=True)
    z[:, SHAPE:SHAPE + BODY_POSITION] *= BODY_WEIGHT
    return z


def build_classifier(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(expand)),
        ("scale", StandardScaler()),
        ("weight", FunctionTransformer(weight_body)),
        ("svm", SVC(C=10, gamma="scale", probability=True, random_state=seed)),
    ])
