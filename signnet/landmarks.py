"""Hand landmark extraction and normalisation.

A hand becomes 21 (x, y) keypoints. They are made independent of where the
hand is in the frame (relative to the wrist), how big it is (scaled to unit
size) and which hand is used (left hands are mirrored), so the classifier only
has to learn the hand shape.
"""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
FEATURES = NUM_LANDMARKS * 2

# MediaPipe hand skeleton, used for drawing.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def normalize(points: np.ndarray, mirror: bool = False) -> np.ndarray:
    """Normalise (21, 2) pixel or relative coordinates into a flat 42-vector."""
    pts = np.asarray(points, dtype=np.float32).reshape(NUM_LANDMARKS, 2).copy()
    pts -= pts[0]
    if mirror:
        pts[:, 0] = -pts[:, 0]
    scale = np.abs(pts).max()
    if scale > 0:
        pts /= scale
    return pts.reshape(FEATURES)


class HandTracker:
    """Thin wrapper around MediaPipe Hands that returns normalised features."""

    def __init__(self, static_images: bool = False, min_confidence: float = 0.4):
        import mediapipe as mp

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_images,
            max_num_hands=1,
            min_detection_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (features, pixel_points) for the first hand, or None."""
        import cv2

        height, width = frame_bgr.shape[:2]
        result = self._hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_hand_landmarks:
            return None
        hand = result.multi_hand_landmarks[0]
        pixels = np.array(
            [[lm.x * width, lm.y * height] for lm in hand.landmark], dtype=np.float32
        )
        is_left = False
        if result.multi_handedness:
            is_left = result.multi_handedness[0].classification[0].label == "Left"
        return normalize(pixels, mirror=is_left), pixels

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def draw_hand(frame_bgr: np.ndarray, pixels: np.ndarray, color=(80, 200, 120)) -> None:
    import cv2

    pts = pixels.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame_bgr, tuple(p), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, tuple(p), 4, color, 1, cv2.LINE_AA)
