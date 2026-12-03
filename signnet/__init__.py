"""SignNet II: two-way sign language translation.

Sign to text: MediaPipe hand landmarks -> joint-distance features -> SVM -> word.
Text to sign: sentence -> vocabulary words -> reference sign images.
"""

from .vocabulary import LABELS

__all__ = ["LABELS"]
__version__ = "2.0.0"
