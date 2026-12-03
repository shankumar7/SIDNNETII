"""Turn the image dataset into features.

    python scripts/extract_landmarks.py

Reads data/dataset/<word>/*.jpg and writes data/landmarks.npz with
X (n, 103) features (hand shape + body context, see signnet/body.py),
y (n,) class indices and the source image paths. Images where no hand is
found are skipped and counted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signnet.body import BodyTracker  # noqa: E402
from signnet.vocabulary import LABELS, ROOT  # noqa: E402

DATASET = ROOT / "data" / "dataset"
OUTPUT = ROOT / "data" / "landmarks.npz"


def main() -> None:
    features, targets, paths = [], [], []
    with BodyTracker(static_images=True, min_confidence=0.3) as tracker:
        for index, label in enumerate(LABELS):
            images = sorted((DATASET / label).glob("*.jpg"))
            found = 0
            for path in images:
                frame = cv2.imread(str(path))
                if frame is None:
                    continue
                hit = tracker.detect(frame)
                if hit is None:
                    continue
                features.append(hit[0])
                targets.append(index)
                paths.append(str(path.relative_to(ROOT)))
                found += 1
            print(f"{label:>10}: {found:3d} / {len(images):3d} images with a hand")

    np.savez_compressed(
        OUTPUT, X=np.asarray(features, np.float32), y=np.asarray(targets, np.int64), paths=np.asarray(paths)
    )
    print(f"\nSaved {len(features)} samples to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
