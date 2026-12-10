"""Student classifiers at controlled compression ratios.

Compression is defined by parameter-count ratio relative to the teacher, not
by an arbitrary "small" architecture -- report the exact ratio achieved,
since layer-width compression doesn't hit a target ratio exactly.
"""
from __future__ import annotations
from models.teacher import MLPClassifier

# hidden-size presets approximating common compression ratios for a
# 512-256-128 teacher on ~13 input features. Recompute/report the *actual*
# ratio for your feature count -- these are starting points, not guarantees.
STUDENT_PRESETS = {
    "2x":  (256, 128, 64),
    "4x":  (128, 64, 32),
    "8x":  (64, 32, 16),
    "16x": (32, 16, 8),
}


def build_student(in_features: int, preset: str = "4x", n_classes: int = 2) -> MLPClassifier:
    if preset not in STUDENT_PRESETS:
        raise ValueError(f"Unknown preset {preset}, choose from {list(STUDENT_PRESETS)}")
    return MLPClassifier(in_features, hidden_sizes=STUDENT_PRESETS[preset], n_classes=n_classes)


def compression_ratio(teacher: MLPClassifier, student: MLPClassifier) -> float:
    return teacher.n_params / student.n_params
