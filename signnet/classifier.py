"""The sign-to-text classifier the app ships with.

Each hand is described by its 42 normalised coordinates plus the 210
distances between every pair of joints (scaled so the largest is 1). The
distances capture hand shape directly: how far apart the fingertips are and
how curled each finger is. An RBF support vector machine on these 252
features generalises better on this small dataset than the neural models in
``signnet.model``; see the results in the README.
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .landmarks import NUM_LANDMARKS

_ROWS, _COLS = np.triu_indices(NUM_LANDMARKS, 1)


def geometric_features(x: np.ndarray) -> np.ndarray:
    """(n, 42) normalised coordinates -> (n, 252) coordinates + joint distances."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, NUM_LANDMARKS * 2)
    pts = x.reshape(-1, NUM_LANDMARKS, 2)
    dist = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)[:, _ROWS, _COLS]
    dist /= np.maximum(dist.max(axis=1, keepdims=True), 1e-9)
    return np.hstack([x, dist])


def build_classifier(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(geometric_features)),
        ("scale", StandardScaler()),
        ("svm", SVC(C=10, gamma="scale", probability=True, random_state=seed)),
    ])
