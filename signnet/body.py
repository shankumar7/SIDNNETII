"""Body context: where the hands are relative to the body, and the second hand.

Hand shape alone cannot separate signs that share a shape but differ in
place or in the second hand: *I*, *love* and *sorry* are all made against the
chest, and *help* and *how* are two-handed. MediaPipe Holistic tracks the
upper body and both hands, and this module turns that into a small set of
position features that are added to the hand-shape features.

All positions are measured from the centre of the shoulders and divided by
the shoulder width, so they do not depend on where the signer stands or how
close they are to the camera. When the signing hand is the left hand, x is
mirrored, as for the hand shape.
"""

from __future__ import annotations

import numpy as np

from .landmarks import FEATURES, NUM_LANDMARKS, normalize

# Pose landmark indices (MediaPipe Pose).
NOSE, LEFT_SHOULDER, RIGHT_SHOULDER = 0, 11, 12

# hand-shape (42) + body context (see context_features)
CONTEXT = 2 + 2 + 2 + 2 + 1 + 2 + FEATURES
TOTAL = FEATURES + CONTEXT


def context_features(
    hand: np.ndarray,
    mirror: bool,
    pose: np.ndarray | None,
    other: np.ndarray | None,
) -> np.ndarray:
    """Body-context features for one frame.

    hand:  (21, 2) pixel keypoints of the signing hand
    pose:  (33, 2) pixel pose keypoints, or None when the body is not visible
    other: (21, 2) pixel keypoints of the second hand, or None
    """
    hand = np.asarray(hand, dtype=np.float32).reshape(NUM_LANDMARKS, 2)
    out = np.zeros(CONTEXT, dtype=np.float32)
    sign = -1.0 if mirror else 1.0

    if pose is not None:
        pose = np.asarray(pose, dtype=np.float32)
        centre = (pose[LEFT_SHOULDER] + pose[RIGHT_SHOULDER]) / 2
        width = float(np.linalg.norm(pose[LEFT_SHOULDER] - pose[RIGHT_SHOULDER])) or 1.0

        def rel(p: np.ndarray) -> np.ndarray:
            v = (p - centre) / width
            return np.array([sign * v[0], v[1]], dtype=np.float32)

        out[0:2] = rel(hand[0])                    # wrist relative to the chest
        out[2:4] = rel(hand.mean(axis=0))           # hand centre relative to the chest
        out[4:6] = rel(pose[NOSE])                  # face position (head tilt, framing)
        out[6:8] = (hand.max(0) - hand.min(0)) / width  # hand size relative to the body
    if other is not None:
        other = np.asarray(other, dtype=np.float32).reshape(NUM_LANDMARKS, 2)
        scale = float(np.abs(hand - hand[0]).max()) or 1.0
        out[8] = 1.0                                # second hand present
        v = (other[0] - hand[0]) / scale
        out[9:11] = [sign * v[0], v[1]]             # second wrist relative to the first
        out[11:] = normalize(other, mirror=not mirror)
    return out


class BodyTracker:
    """MediaPipe Holistic wrapper returning hand shape + body context.

    The signing hand is the larger of the visible hands (the one nearer the
    camera, or the dominant hand when both are similar).
    """

    def __init__(self, static_images: bool = False, min_confidence: float = 0.4):
        import mediapipe as mp

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=static_images,
            model_complexity=1,
            min_detection_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (features, signing-hand pixel points), or None without a hand."""
        import cv2

        h, w = frame_bgr.shape[:2]
        result = self._holistic.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        def px(landmarks):
            if landmarks is None:
                return None
            return np.array([[lm.x * w, lm.y * h] for lm in landmarks.landmark], dtype=np.float32)

        # Holistic labels hands from the signer's point of view.
        right, left = px(result.right_hand_landmarks), px(result.left_hand_landmarks)
        if right is None and left is None:
            return None
        return features_from_points(right, left, px(result.pose_landmarks))

    def close(self) -> None:
        self._holistic.close()

    def __enter__(self) -> BodyTracker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _size(points: np.ndarray) -> float:
    return float(np.ptp(points, axis=0).max())


def features_from_points(
    right: np.ndarray | None, left: np.ndarray | None, pose: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Combine tracked keypoints into the (TOTAL,) feature vector."""
    if right is not None and (left is None or _size(right) >= _size(left)):
        hand, other, mirror = right, left, False
    else:
        hand, other, mirror = left, right, True
    shape = normalize(hand, mirror=mirror)
    return np.concatenate([shape, context_features(hand, mirror, pose, other)]), hand
