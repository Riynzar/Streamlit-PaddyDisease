"""Konfigurasi global untuk aplikasi web Paddy Doctor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

# Direktori root proyek & lokasi penyimpanan bobot model
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Flag global untuk mode Dummy/Placeholder.
# False = otomatis memuat bobot asli (.pt / .joblib) yang tersedia di folder models/,
# dan fallback aman ke placeholder hanya untuk skenario yang bobotnya belum tersedia.
# Set env PADDY_USE_DUMMY_MODEL=true jika ingin memaksa semua model ke mode Dummy.
USE_DUMMY_MODEL: bool = os.getenv("PADDY_USE_DUMMY_MODEL", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
}

# Daftar 10 kelas dataset Paddy Doctor (urutan alfabetis standar)
CLASS_NAMES: List[str] = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
]

# Nama tampilan yang rapi untuk setiap kelas
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "blast": "Blast",
    "brown_spot": "Brown Spot",
    "dead_heart": "Dead Heart",
    "downy_mildew": "Downy Mildew",
    "hispa": "Hispa",
    "normal": "Normal (Sehat)",
    "tungro": "Tungro",
}

# Daftar varietas padi pada dataset Paddy Doctor
VARIETIES: List[str] = [
    "ADT45",
    "IR20",
    "KarnatakaPonni",
    "Onthanel",
    "Ponni",
    "Surya",
    "Zonal",
    "AndraPonni",
    "AtchayaPonni",
    "RR",
]

# Rentang umur tanaman (dalam hari setelah tanam)
AGE_MIN: int = 45
AGE_MAX: int = 82
AGE_DEFAULT: int = 60

# Mode prediksi yang tersedia pada sidebar
MODE_IMAGE_ONLY: str = "Citra"
MODE_IMAGE_METADATA: str = "Citra + metadata"
PREDICTION_MODES: List[str] = [MODE_IMAGE_ONLY, MODE_IMAGE_METADATA]

# Parameter preprocessing citra standar sesuai notebook S1–S4 (256x256)
IMAGE_SIZE: Tuple[int, int] = (256, 256)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
