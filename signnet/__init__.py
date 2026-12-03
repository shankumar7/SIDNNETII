"""SignNet II: two-way sign language translation.

Sign to text: MediaPipe Holistic -> hand shape + body position -> SVM -> word.
Text to sign: sentence -> vocabulary words -> reference sign images.
"""

from .vocabulary import LABELS

__all__ = ["LABELS"]
__version__ = "2.1.0"
