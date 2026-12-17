"""Hasil evaluasi test set (1.562 citra, split 70/15/15, seed 42) sesuai deck slide 25."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ScenarioResult:
    key: str
    model: str
    note: str
    accuracy: float  # akurasi test (0–1)
    macro_f1: float  # macro-F1 test (0–1)
    nodup_accuracy: float  # akurasi tanpa near-duplicate (0–1)
    f1_bacterial: float  # F1 kelas bakteri (skala 0–100, seperti di deck)


RESULTS: List[ScenarioResult] = [
    ScenarioResult("Baseline", "CNN", "CNN dari nol, tanpa augmentasi", 0.8982, 0.885, 0.874, 86.3),
    ScenarioResult("S1", "CNN + aug + sampler", "Augmentasi & weighted sampler", 0.8803, 0.876, 0.869, 88.2),
    ScenarioResult("S2", "ResNet-50", "Transfer learning ImageNet", 0.9693, 0.967, 0.969, 97.5),
    ScenarioResult("S3", "EfficientNet-B0", "Backbone ringan, akurasi setara", 0.9667, 0.965, 0.964, 97.2),
    ScenarioResult("S4", "Swin-Tiny + metadata", "Fusi citra + varietas & umur (concat)", 0.9782, 0.975, 0.976, 97.8),
    ScenarioResult("S5", "Soft voting", "Rata-rata probabilitas 5 base model", 0.9795, 0.977, 0.978, 98.3),
]

BEST_KEY = "S5"
TEST_IMAGES = 1562
NUM_CLASSES = 10
KAGGLE_PRIVATE = 0.9827

