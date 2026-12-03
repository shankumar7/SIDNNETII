"""Landmark augmentation for the neural comparison models (NumPy only)."""

from __future__ import annotations

import numpy as np

from .landmarks import NUM_LANDMARKS


def augment(features: np.ndarray, rng: np.random.Generator, copies: int = 8) -> np.ndarray:
    """Make ``copies`` jittered versions of each sample.

    Each copy is rotated by up to 15 degrees, squashed or stretched by up to
    10 percent per axis and given a little per-joint noise, then
    re-normalised, which mimics different camera angles and hand sizes.
    """
    pts = features.reshape(-1, NUM_LANDMARKS, 2)
    out = []
    for _ in range(copies):
        angle = rng.uniform(-np.pi / 12, np.pi / 12, size=len(pts))
        cos, sin = np.cos(angle), np.sin(angle)
        rot = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)
        p = np.einsum("nij,nkj->nki", rot, pts)
        p *= rng.uniform(0.9, 1.1, size=(len(pts), 1, 2))
        p += rng.normal(0, 0.02, size=p.shape)
        p -= p[:, :1]
        p /= np.abs(p).max(axis=(1, 2), keepdims=True)
        out.append(p.reshape(len(pts), -1))
    return np.concatenate(out).astype(np.float32)
