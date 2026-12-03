"""Sign-to-text models.

``build_transformer`` is the SignNet II model. It reads the hand two ways:

* as 21 joint tokens: a learned embedding marks which joint each token is and
  two transformer encoder blocks let every joint attend to every other joint;
* as geometry: the 210 distances between every pair of joints (how far apart
  the fingertips are, how curled each finger is), computed inside the model.

Both views are combined before the hand is classified, so the model still
takes the same 42 numbers as input.

``build_baseline`` reproduces the original prototype (1x1 convolutions, an
additive attention layer and an LSTM over the flat feature vector) so the two
can be compared on the same data.
"""

from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from .landmarks import NUM_LANDMARKS


@keras.saving.register_keras_serializable(package="signnet")
class JointEmbedding(layers.Layer):
    """Adds a learned embedding for each joint index to the token features."""

    def __init__(self, num_tokens: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.dim = dim
        self.embedding = layers.Embedding(num_tokens, dim)

    def call(self, x):
        positions = ops.arange(self.num_tokens)
        return x + self.embedding(positions)

    def get_config(self):
        return {**super().get_config(), "num_tokens": self.num_tokens, "dim": self.dim}


@keras.saving.register_keras_serializable(package="signnet")
class AdditiveAttention(layers.Layer):
    """Attention layer from the original prototype, ported to Keras 3."""

    def build(self, input_shape):
        self.w = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")

    def call(self, x):
        scores = ops.tanh(ops.matmul(x, self.w) + self.b)
        return x * ops.softmax(scores, axis=1)


@keras.saving.register_keras_serializable(package="signnet")
class PairwiseDistances(layers.Layer):
    """Distances between every pair of joints, scaled so the largest is 1."""

    def call(self, x):
        pts = ops.reshape(x, (-1, NUM_LANDMARKS, 2))
        diff = ops.expand_dims(pts, 2) - ops.expand_dims(pts, 1)
        dist = ops.sqrt(ops.sum(diff * diff, axis=-1) + 1e-9)
        rows, cols = np.triu_indices(NUM_LANDMARKS, 1)
        flat = ops.reshape(dist, (-1, NUM_LANDMARKS * NUM_LANDMARKS))
        upper = ops.take(flat, rows * NUM_LANDMARKS + cols, axis=1)
        return upper / (ops.max(upper, axis=1, keepdims=True) + 1e-9)


def _encoder_block(x, dim: int, heads: int, ff_dim: int, dropout: float):
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(ff_dim, activation="gelu")(x)
    ff = layers.Dense(dim)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(ff))


def build_transformer(
    num_classes: int,
    dim: int = 64,
    heads: int = 4,
    ff_dim: int = 128,
    blocks: int = 2,
    dropout: float = 0.1,
    geometric: bool = True,
) -> keras.Model:
    inputs = keras.Input(shape=(NUM_LANDMARKS * 2,), name="landmarks")
    x = layers.Reshape((NUM_LANDMARKS, 2))(inputs)
    x = layers.Dense(dim)(x)
    x = JointEmbedding(NUM_LANDMARKS, dim)(x)
    for _ in range(blocks):
        x = _encoder_block(x, dim, heads, ff_dim, dropout)
    x = layers.GlobalAveragePooling1D()(x)
    if geometric:
        geometry = PairwiseDistances()(inputs)
        geometry = layers.Dense(128, activation="gelu")(geometry)
        geometry = layers.Dropout(0.2)(geometry)
        x = layers.Concatenate()([x, geometry])
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="gelu")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="word")(x)
    model = keras.Model(inputs, outputs, name="signnet_transformer")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=2e-3, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_baseline(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(NUM_LANDMARKS * 2,), name="landmarks")
    x = layers.Reshape((NUM_LANDMARKS * 2, 1, 1))(inputs)
    x = layers.Conv2D(64, (1, 1), activation="relu")(x)
    x = layers.Conv2D(32, (1, 1), activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.RepeatVector(3)(x)
    x = AdditiveAttention()(x)
    x = layers.LSTM(32)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="signnet_baseline")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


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
