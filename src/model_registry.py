"""Registry modular untuk skenario model S1–S5 beserta loader cached (@st.cache_resource)."""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import streamlit as st

from src.config import (
    CLASS_NAMES,
    MODE_IMAGE_METADATA,
    MODE_IMAGE_ONLY,
    MODELS_DIR,
    PROJECT_ROOT,
    USE_DUMMY_MODEL,
    VARIETIES,
)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata deskriptif untuk setiap skenario model Paddy Doctor."""

    key: str
    name: str
    weight_filename: str
    requires_metadata: bool
    model_type: str  # "pytorch" | "joblib" | "ensemble"
    description: str
    normalize_imagenet: bool = True
    supports_gradcam: bool = False
    keep_cached: bool = True
    image_size: int = 256  # sisi input persegi (S4 Swin-T memakai 224)
    pre_resize: int = 0  # >0: resize ke sisi ini dulu sebelum image_size (cache 256 px notebook S5)
    tta_flip: bool = False  # rata-rata prediksi citra asli dan citra di-flip horizontal
    takes_metadata: bool = False  # forward(x, meta) walau metadata tidak wajib (anggota S5)
    backbone: str = ""  # khusus anggota S5: "resnet50" | "effb0" | "swint"
    fusion: str = ""  # khusus anggota S5: "none" | "concat" | "gated"
    # Khusus model_type="ensemble": kunci model anggota default (bisa di-override via manifest)
    ensemble_members: Tuple[str, ...] = ()

    @property
    def is_ensemble(self) -> bool:
        return self.model_type == "ensemble"

    @property
    def display_name(self) -> str:
        return f"{self.key} — {self.name}"

    @property
    def weight_path(self) -> Path:
        return MODELS_DIR / self.weight_filename


@dataclass
class DummyModelHandle:
    """Placeholder ringan saat USE_DUMMY_MODEL=True atau bobot skenario belum tersedia."""

    spec: ModelSpec
    is_dummy: bool = True


# Default hemat RAM untuk Streamlit Community Cloud (~1 GB RAM):
# model besar (S1 222 MB & S2 90 MB) dimuat on-demand lalu langsung dilepas dari RAM.
# Set PADDY_CACHE_ALL_MODELS=true jika deploy di server ber-RAM besar (mis. 16 GB).
CACHE_ALL_MODELS: bool = os.getenv("PADDY_CACHE_ALL_MODELS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
}

# Registry utama 5 skenario proyek Paddy Doctor (mudah ditambah atau dikurangi)
MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "S1": ModelSpec(
        key="S1",
        name="CNN + aug + sampler",
        weight_filename="s1_best.pt",
        requires_metadata=False,
        model_type="pytorch",
        description="CNN 3 blok dari nol dengan augmentasi paper Paddy Doctor dan WeightedRandomSampler (skala 0..1).",
        normalize_imagenet=False,
        supports_gradcam=True,
        keep_cached=False,
    ),
    "S2": ModelSpec(
        key="S2",
        name="ResNet-50",
        weight_filename="s2_best.pt",
        requires_metadata=False,
        model_type="pytorch",
        description="Transfer learning ResNet-50 menggunakan input citra daun.",
        normalize_imagenet=True,
        supports_gradcam=True,
        keep_cached=False,
    ),
    "S3": ModelSpec(
        key="S3",
        name="EfficientNet-B0",
        weight_filename="s3_best.pt",
        requires_metadata=False,
        model_type="pytorch",
        description="Transfer learning EfficientNet-B0 (Model Utama Citra & sumber Grad-CAM).",
        normalize_imagenet=True,
        supports_gradcam=True,
        keep_cached=True,
    ),
    "S4": ModelSpec(
        key="S4",
        name="Fusi Multimodal",
        weight_filename="s4_swint_concat.pt",
        requires_metadata=True,
        model_type="pytorch",
        description="Fusi fitur citra Swin-T dengan metadata varietas dan umur tanaman (concat, 224 px).",
        normalize_imagenet=True,
        supports_gradcam=False,
        keep_cached=True,
        image_size=224,
    ),
    "S5": ModelSpec(
        key="S5",
        name="Ensemble Heterogen",
        weight_filename="",  # Soft voting tidak membutuhkan file bobot sendiri
        requires_metadata=True,
        model_type="ensemble",
        description=(
            "Soft voting: rata-rata probabilitas softmax empat base model S5 "
            "(ResNet-50, EfficientNet-B0 concat & gated, Swin-T concat); LightGBM tidak disertakan."
        ),
        normalize_imagenet=True,
        supports_gradcam=False,
        keep_cached=True,
        ensemble_members=(
            "S5-resnet50_image",
            "S5-effb0_concat",
            "S5-effb0_gated",
            "S5-swint_concat",
        ),
    ),
}


def _s5_member(name: str, backbone: str, fusion: str, description: str, **kwargs: Any) -> ModelSpec:
    return ModelSpec(
        key=f"S5-{name}",
        name=description,
        weight_filename=f"s5_{name}.pt",
        requires_metadata=fusion != "none",
        model_type="pytorch",
        description=f"Base model S5 (s5_ensemble_pretrained.ipynb): {description}.",
        takes_metadata=True,
        backbone=backbone,
        fusion=fusion,
        **kwargs,
    )


# Base model khusus S5, dilatih ulang di s5_ensemble_pretrained.ipynb pada split yang sama.
# Tidak masuk MODEL_REGISTRY supaya tidak tampil sebagai skenario di tabel perbandingan.
# ResNet-50 (90 MB) tidak ditahan di RAM, sama seperti S2.
S5_MEMBER_SPECS: Dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        _s5_member("resnet50_image", "resnet50", "none", "ResNet-50 citra saja", keep_cached=False),
        _s5_member("effb0_concat", "effb0", "concat", "EfficientNet-B0 + metadata (concat)"),
        _s5_member("effb0_gated", "effb0", "gated", "EfficientNet-B0 + metadata (gated)"),
        _s5_member(
            "swint_concat", "swint", "concat", "Swin-T + metadata (concat)",
            image_size=224, pre_resize=256, tta_flip=True,
        ),
    )
}

# Model Utama default berdasarkan Mode Prediksi
# - Mode "Citra": sementara memakai S2 (ResNet-50)
# - Mode "Citra + metadata": S5 (soft voting 4 base model S5; fallback ke S4 bila tidak ada bobotnya)
DEFAULT_PRIMARY_MODEL: Dict[str, str] = {
    MODE_IMAGE_ONLY: "S3",
    MODE_IMAGE_METADATA: "S5",
}

# Model sumber utama untuk visualisasi Grad-CAM (mengikuti Model Utama citra saat ini: S2)
GRADCAM_MODEL_KEY: str = "S3"


def get_model_spec(model_key: str) -> ModelSpec:
    """Mengambil spesifikasi skenario (mis. 'S3') atau anggota S5 (mis. 'S5-effb0_gated')."""
    if model_key in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_key]
    if model_key in S5_MEMBER_SPECS:
        return S5_MEMBER_SPECS[model_key]
    raise KeyError(f"Skenario model '{model_key}' tidak ditemukan di MODEL_REGISTRY.")


def get_primary_model_key(mode: str) -> str:
    """Menentukan Model Utama berdasarkan mode prediksi aktif."""
    if mode == MODE_IMAGE_METADATA and (not USE_DUMMY_MODEL):
        if has_real_weight("S5"):
            return "S5"
        if has_real_weight("S4"):
            return "S4"
    return DEFAULT_PRIMARY_MODEL.get(mode, "S2")


def get_comparison_model_keys(primary_key: str) -> List[str]:
    """Mengembalikan daftar kunci model pembanding selain Model Utama."""
    return [key for key in MODEL_REGISTRY if key != primary_key]


def load_s4_metadata_config() -> Dict[str, Any]:
    """Membaca konfigurasi preprocessing tabular S4 (varieties alfabetis, age_mean, age_std, fusion)."""
    manifest_path = MODELS_DIR / "model_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if "s4" in manifest:
                return manifest["s4"]
        except Exception:
            pass

    tab_path = PROJECT_ROOT / "paddy-work" / "tabular_preprocess.json"
    if tab_path.exists():
        try:
            tab = json.loads(tab_path.read_text(encoding="utf-8"))
            return {
                "fusion": None,
                "varieties": tab["varieties"],
                "age_mean": float(tab["age_mean"]),
                "age_std": float(tab["age_std"]),
                "n_meta": len(tab["varieties"]) + 2,
            }
        except Exception:
            pass

    sorted_vars = sorted(VARIETIES)
    return {
        "fusion": None,
        "varieties": sorted_vars,
        "age_mean": 64.08,
        "age_std": 8.95,
        "n_meta": len(sorted_vars) + 2,
    }


def load_s5_ensemble_config() -> Dict[str, Any]:
    """Membaca konfigurasi soft voting S5 dari model_manifest.json (kunci "s5").

    Format opsional di manifest:
        "s5": {"members": ["S5-resnet50_image", "S5-effb0_concat", ...],
               "weights": {"S5-resnet50_image": 1.0, ...}}
    Bobot tidak harus berjumlah 1 (dinormalisasi saat inferensi). Default: bobot sama rata.
    """
    spec = MODEL_REGISTRY["S5"]
    members: List[str] = list(spec.ensemble_members)
    weights: Dict[str, float] = {}

    manifest_path = MODELS_DIR / "model_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            s5_cfg = manifest.get("s5", {}) or {}
            members = list(s5_cfg.get("members", members))
            weights = {str(k): float(v) for k, v in (s5_cfg.get("weights") or {}).items()}
        except Exception:
            pass

    members = [
        key for key in members
        if key in S5_MEMBER_SPECS
        or (key in MODEL_REGISTRY and not MODEL_REGISTRY[key].is_ensemble)
    ]
    return {
        "members": members,
        "weights": {key: max(0.0, weights.get(key, 1.0)) for key in members},
    }


def _load_real_pytorch_model(spec: ModelSpec) -> Any:
    """Memuat bobot PyTorch (.pt) pada CPU menggunakan arsitektur persis notebook S1–S5."""
    import torch

    # mmap: tensor dibaca langsung dari file (tanpa salinan penuh di RAM, jauh lebih cepat)
    raw_ckpt = torch.load(spec.weight_path, map_location="cpu", weights_only=True, mmap=True)
    state_dict = (
        raw_ckpt["model_state_dict"]
        if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
        else raw_ckpt
    )

    num_classes = len(CLASS_NAMES)
    # Bangun di device "meta": lewati inisialisasi acak bobot (~1 detik untuk S1+S2)
    # yang toh langsung ditimpa bobot asli lewat load_state_dict(assign=True).
    # timm (Swin-T) menghitung buffer posisi saat inisialisasi, jadi tidak bisa di device "meta".
    device = "cpu" if any(k.startswith("enc.") for k in state_dict) else "meta"
    with torch.device(device):
        model = _build_architecture(spec, state_dict, num_classes)
    model.load_state_dict(state_dict, assign=True)
    model.eval()
    return model


def _build_architecture(spec: ModelSpec, state_dict: Dict[str, Any], num_classes: int) -> Any:
    """Membangun arsitektur kosong sesuai skenario (dipanggil di dalam konteks device meta)."""
    from src.architectures import (
        EffFusion,
        S5Fusion,
        SwinFusion,
        build_s1_cnn,
        build_s2_resnet50,
        build_s3_efficientnet_b0,
    )

    if spec.key in S5_MEMBER_SPECS:
        n_meta = len(VARIETIES) + 2
        if spec.backbone == "swint":
            return SwinFusion(fusion=spec.fusion, n_meta=n_meta, n_cls=num_classes, pretrained=False)
        return S5Fusion(backbone=spec.backbone, fusion=spec.fusion, n_meta=n_meta, n_cls=num_classes)
    if spec.key == "S1":
        model = build_s1_cnn(num_classes=num_classes)
    elif spec.key == "S2":
        model = build_s2_resnet50(num_classes=num_classes, pretrained=False, dropout=0.3)
    elif spec.key == "S3":
        model = build_s3_efficientnet_b0(num_classes=num_classes, pretrained=False, dropout=0.3)
    elif spec.key == "S4":
        s4_cfg = load_s4_metadata_config()
        n_meta = int(s4_cfg.get("n_meta", len(VARIETIES) + 2))
        if any(k.startswith("enc.") for k in state_dict):
            # Checkpoint Swin-T (timm) dari S4d_swin_30epoch: encoder berawalan "enc."
            return SwinFusion(fusion="concat", n_meta=n_meta, n_cls=num_classes, pretrained=False)
        fusion = s4_cfg.get("fusion")
        if fusion not in {"concat", "gated", "none"}:
            # Deteksi otomatis tipe fusi langsung dari kunci state_dict
            fusion = "gated" if any(k.startswith("gate.") for k in state_dict) else "concat"
        model = EffFusion(fusion=fusion, n_meta=n_meta, n_cls=num_classes, pretrained=False)
    else:
        raise ValueError(f"Arsitektur PyTorch belum didefinisikan untuk {spec.key}")
    return model


def _load_real_joblib_model(spec: ModelSpec) -> Any:
    """Memuat model berbasis scikit-learn/joblib (.joblib) untuk skenario bertipe "joblib"."""
    return joblib.load(spec.weight_path)


def has_real_weight(model_key: str) -> bool:
    """Mengecek apakah file bobot asli untuk skenario tertentu sudah tersedia di models/.

    Untuk ensemble soft voting: True jika minimal satu anggotanya memiliki bobot asli.
    """
    spec = get_model_spec(model_key)
    if spec.is_ensemble:
        return any(has_real_weight(key) for key in load_s5_ensemble_config()["members"])
    return spec.weight_path.exists()


def _load_model_uncached(model_key: str, use_dummy: bool) -> Any:
    """Memuat model langsung dari disk tanpa ditahan di cache RAM permanen."""
    spec = get_model_spec(model_key)

    if use_dummy or not spec.weight_path.exists():
        return DummyModelHandle(spec=spec, is_dummy=True)

    if spec.model_type == "pytorch":
        return _load_real_pytorch_model(spec)
    if spec.model_type == "joblib":
        return _load_real_joblib_model(spec)

    raise ValueError(f"Tipe model tidak dikenali untuk {model_key}: {spec.model_type}")


@st.cache_resource(show_spinner=False)
def _load_model_cached(model_key: str, use_dummy: bool, weight_mtime: float) -> Any:
    """Internal cached loader yang otomatis memuat ulang jika file bobot berubah di disk."""
    _ = weight_mtime
    return _load_model_uncached(model_key=model_key, use_dummy=use_dummy)


def should_cache_model(model_key: str) -> bool:
    """Menentukan apakah model ditahan di @st.cache_resource atau dilepas setelah inferensi."""
    return CACHE_ALL_MODELS or get_model_spec(model_key).keep_cached


def load_model(model_key: str, use_dummy: bool = USE_DUMMY_MODEL) -> Any:
    """Memuat satu model berdasarkan model_key.

    - Model ringan/utama (S3, S4, S5) ditahan di cache @st.cache_resource agar instan.
    - Model besar (S1, S2) dimuat on-demand lalu dilepas dari RAM setelah inferensi
      agar aman pada server ber-RAM ~1 GB (Streamlit Community Cloud).
    """
    spec = get_model_spec(model_key)
    if spec.is_ensemble:
        raise ValueError(
            f"{spec.display_name} adalah ensemble soft voting tanpa bobot sendiri; "
            "gunakan anggota-anggotanya (lihat load_s5_ensemble_config)."
        )
    if should_cache_model(model_key):
        weight_mtime: float = spec.weight_path.stat().st_mtime if spec.weight_path.exists() else -1.0
        return _load_model_cached(model_key=model_key, use_dummy=use_dummy, weight_mtime=weight_mtime)
    return _load_model_uncached(model_key=model_key, use_dummy=use_dummy)


@st.cache_resource(show_spinner=False)
def load_all_models(use_dummy: bool = USE_DUMMY_MODEL) -> Dict[str, Any]:
    """Memuat seluruh model berbobot (S1–S4) secara cached. S5 dihitung dari anggotanya."""
    return {
        model_key: load_model(model_key, use_dummy=use_dummy)
        for model_key, spec in MODEL_REGISTRY.items()
        if not spec.is_ensemble
    }


def get_preferred_gradcam_model_key(use_dummy: bool = USE_DUMMY_MODEL) -> Optional[str]:
    """Memilih model CNN asli terbaik yang tersedia untuk Grad-CAM (prioritas S2 -> S3 -> S1)."""
    if use_dummy:
        return None
    for key in (GRADCAM_MODEL_KEY, "S3", "S2", "S1"):
        if has_real_weight(key):
            return key
    return None


def _warmup(use_dummy: bool) -> None:
    """Impor torch/torchvision & muat model ber-cache di belakang layar.

    Tanpa ini, prediksi pertama setelah server menyala menunggu ~10 detik
    (impor torch + torchvision + bangun semua model).
    """
    try:
        for key, spec in [*MODEL_REGISTRY.items(), *S5_MEMBER_SPECS.items()]:
            if spec.is_ensemble:
                continue
            model = load_model(key, use_dummy=use_dummy)
            # Model tanpa cache (S1/S2) dibuang lagi; yang tersisa hanya cache disk OS yang hangat
            del model
    except Exception:  # pemanasan tidak boleh menjatuhkan aplikasi
        logging.getLogger(__name__).exception("Pemanasan model gagal")


@st.cache_resource(show_spinner=False)
def start_warmup(use_dummy: bool = USE_DUMMY_MODEL) -> threading.Thread:
    """Mulai pemanasan sekali per proses server; dipanggil tiap kunjungan tapi hanya jalan sekali."""
    thread = threading.Thread(target=_warmup, args=(use_dummy,), name="paddy-warmup", daemon=True)
    thread.start()
    return thread
