"""Pipeline inferensi untuk Model Utama (Top-3) dan Model Pembanding (Top-1)."""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODE_IMAGE_ONLY,
    USE_DUMMY_MODEL,
)
from src.model_registry import (
    DummyModelHandle,
    ModelSpec,
    get_comparison_model_keys,
    get_model_spec,
    get_primary_model_key,
    load_model,
    load_s4_metadata_config,
    load_s5_ensemble_config,
    should_cache_model,
)


@dataclass(frozen=True)
class ClassPrediction:
    """Satu entri prediksi kelas beserta skor probabilitas (0.0–1.0)."""

    class_name: str
    display_name: str
    probability: float


@dataclass(frozen=True)
class ModelPredictionResult:
    """Hasil inferensi lengkap untuk satu skenario model."""

    spec: ModelSpec
    available: bool
    is_dummy: bool
    top_predictions: List[ClassPrediction]
    all_probabilities: Dict[str, float]
    unavailable_reason: Optional[str] = None

    @property
    def top1(self) -> Optional[ClassPrediction]:
        return self.top_predictions[0] if self.top_predictions else None


@dataclass(frozen=True)
class InferenceBundle:
    """Bundel hasil inferensi untuk seluruh panel output aplikasi."""

    mode: str
    metadata_used: Optional[Dict[str, Any]]
    is_dummy: bool
    primary: ModelPredictionResult
    comparisons: List[ModelPredictionResult]


def compute_image_signature(image: Image.Image) -> str:
    """Menghasilkan hash SHA-256 deterministik dari konten piksel citra RGB."""
    normalized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _derive_seed(*parts: str) -> int:
    """Menghasilkan seed integer 32-bit deterministik dari kumpulan string."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def preprocess_image(
    image: Image.Image,
    normalize_imagenet: bool = True,
    image_size: int = IMAGE_SIZE[0],
    pre_resize: int = 0,
) -> np.ndarray:
    """Preprocessing citra sesuai notebook S1–S5 (Resize persegi, ToTensor, opsional Normalize).

    pre_resize > 0: resize ke sisi itu dulu (cache PNG 256 px di notebook S5), baru ke image_size.
    """
    rgb_img = image.convert("RGB")
    if pre_resize and pre_resize != image_size:
        rgb_img = rgb_img.resize((pre_resize, pre_resize), Image.Resampling.BILINEAR)
    rgb_img = rgb_img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    if normalize_imagenet:
        mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
        std = np.asarray(IMAGENET_STD, dtype=np.float32)
        arr = (arr - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def encode_metadata(metadata: Optional[Dict[str, Any]]) -> np.ndarray:
    """Mengubah metadata varietas & umur menjadi vektor 12-dim sesuai S4d_swin_30epoch.ipynb.

    Urutan fitur: [10 one-hot varietas terurut alfabetis, z-score age, missing_flag].
    """
    cfg = load_s4_metadata_config()
    varieties: List[str] = list(cfg["varieties"])
    age_mean: float = float(cfg["age_mean"])
    age_std: float = max(1e-6, float(cfg["age_std"]))
    n_meta = len(varieties) + 2

    if metadata is None:
        vec = np.zeros(n_meta, dtype=np.float32)
        vec[-1] = 1.0  # missing_flag = 1
        return vec

    variety = str(metadata.get("variety", ""))
    age = float(metadata.get("age", age_mean))

    one_hot = np.zeros(len(varieties), dtype=np.float32)
    if variety in varieties:
        one_hot[varieties.index(variety)] = 1.0

    age_z = np.array([(age - age_mean) / age_std], dtype=np.float32)
    missing_flag = np.array([0.0], dtype=np.float32)
    return np.concatenate([one_hot, age_z, missing_flag], axis=0)


def _predict_dummy_probabilities(
    spec: ModelSpec,
    image_signature: str,
    metadata: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Menghasilkan distribusi probabilitas 10 kelas deterministik dan realistis."""
    num_classes = len(CLASS_NAMES)
    meta_str = (
        json.dumps(metadata, sort_keys=True)
        if (spec.requires_metadata and metadata is not None)
        else "image_only"
    )

    base_rng = np.random.default_rng(_derive_seed("consensus", image_signature))
    consensus_order = base_rng.permutation(num_classes)
    primary_class_idx = int(consensus_order[0])
    secondary_class_idx = int(consensus_order[1])

    model_rng = np.random.default_rng(
        _derive_seed("model", spec.key, image_signature, meta_str)
    )

    confidence_bounds = {
        "S1": (0.65, 0.84),
        "S2": (0.70, 0.88),
        "S3": (0.76, 0.92),
        "S4": (0.78, 0.93),
        "S5": (0.80, 0.94),
    }
    low, high = confidence_bounds.get(spec.key, (0.68, 0.90))

    chosen_top1_idx = primary_class_idx
    if spec.key == "S1" and model_rng.random() < 0.25:
        chosen_top1_idx = secondary_class_idx
    elif spec.key == "S2" and model_rng.random() < 0.12:
        chosen_top1_idx = secondary_class_idx

    top1_prob = float(model_rng.uniform(low, high))

    if spec.requires_metadata and metadata is not None:
        meta_rng = np.random.default_rng(_derive_seed("meta_shift", spec.key, meta_str))
        top1_prob = float(np.clip(top1_prob + meta_rng.uniform(-0.03, 0.03), 0.65, 0.94))

    remaining_mass = 1.0 - top1_prob
    other_indices = [idx for idx in range(num_classes) if idx != chosen_top1_idx]
    model_rng.shuffle(other_indices)

    raw_weights = np.array(
        [
            model_rng.uniform(4.5, 8.0),
            model_rng.uniform(2.0, 4.0),
            *[model_rng.uniform(0.15, 0.9) for _ in range(len(other_indices) - 2)],
        ],
        dtype=np.float64,
    )
    other_probs = (raw_weights / raw_weights.sum()) * remaining_mass

    probs = np.zeros(num_classes, dtype=np.float64)
    probs[chosen_top1_idx] = top1_prob
    for idx, prob in zip(other_indices, other_probs):
        probs[idx] = prob

    return probs / probs.sum()


def _predict_real_probabilities(
    model_obj: Any,
    spec: ModelSpec,
    image: Image.Image,
    metadata: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Menjalankan inferensi model asli PyTorch (S1–S4 dan base model S5)."""
    if spec.model_type == "pytorch":
        import torch

        x_np = preprocess_image(
            image,
            normalize_imagenet=spec.normalize_imagenet,
            image_size=spec.image_size,
            pre_resize=spec.pre_resize,
        )
        x_tensor = torch.from_numpy(x_np)

        with torch.no_grad():
            if spec.key == "S4" or spec.takes_metadata:
                m_tensor = torch.from_numpy(encode_metadata(metadata)).unsqueeze(0)
                run = lambda x: model_obj(x, m_tensor)  # noqa: E731
            else:
                run = model_obj
            probs_t = torch.softmax(run(x_tensor), dim=1)
            if spec.tta_flip:
                # TTA flip horizontal seperti predict_tta di notebook S5 (Swin-T)
                probs_t = (probs_t + torch.softmax(run(torch.flip(x_tensor, [3])), dim=1)) / 2
            probs = probs_t.squeeze(0).cpu().numpy().astype(np.float64)

        probs = np.clip(probs, 0.0, 1.0)
        return probs / probs.sum()

    raise NotImplementedError(
        f"Inferensi untuk tipe model '{spec.model_type}' ({spec.display_name}) belum didukung."
    )


def soft_vote(
    member_probs: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """Soft voting: rata-rata berbobot distribusi probabilitas softmax para anggota."""
    if not member_probs:
        raise ValueError("Soft voting membutuhkan minimal satu anggota.")
    w = np.array([weights.get(key, 1.0) for key in member_probs], dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones_like(w)
    stacked = np.stack([member_probs[key] for key in member_probs], axis=0)
    probs = (w[:, None] * stacked).sum(axis=0) / w.sum()
    return probs / probs.sum()


def _probs_from_result(result: ModelPredictionResult) -> np.ndarray:
    return np.array([result.all_probabilities[name] for name in CLASS_NAMES], dtype=np.float64)


def _predict_ensemble(
    spec: ModelSpec,
    image: Image.Image,
    metadata: Optional[Dict[str, Any]],
    top_k: int,
    use_dummy: bool,
    image_signature: str,
    member_results: Optional[Dict[str, ModelPredictionResult]] = None,
) -> ModelPredictionResult:
    """Prediksi S5 via soft voting atas empat base model S5 berbobot asli.

    Hanya anggota yang memakai bobot asli yang divoting; anggota Dummy diabaikan agar
    tidak mencemari ensemble. Jika tidak ada satu pun anggota asli, S5 jatuh ke Dummy.
    """
    cfg = load_s5_ensemble_config()
    member_results = dict(member_results or {})

    real_probs: Dict[str, np.ndarray] = {}
    for key in cfg["members"]:
        result = member_results.get(key)
        if result is None:
            result = predict_single_model(
                key, image, metadata, top_k=1, use_dummy=use_dummy, image_signature=image_signature
            )
        if result.available and not result.is_dummy:
            real_probs[key] = _probs_from_result(result)

    if not real_probs:
        probs = _predict_dummy_probabilities(spec, image_signature, metadata)
        return _format_prediction_result(spec=spec, probs=probs, top_k=top_k, is_dummy=True)

    probs = soft_vote(real_probs, cfg["weights"])
    return _format_prediction_result(spec=spec, probs=probs, top_k=top_k, is_dummy=False)


def _format_prediction_result(
    spec: ModelSpec,
    probs: np.ndarray,
    top_k: int,
    is_dummy: bool,
) -> ModelPredictionResult:
    """Menyusun probabilitas mentah menjadi objek ModelPredictionResult terurut."""
    sorted_indices = np.argsort(probs)[::-1]
    top_predictions = [
        ClassPrediction(
            class_name=CLASS_NAMES[int(idx)],
            display_name=CLASS_DISPLAY_NAMES[CLASS_NAMES[int(idx)]],
            probability=float(probs[int(idx)]),
        )
        for idx in sorted_indices[:top_k]
    ]
    all_probabilities = {
        CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))
    }
    return ModelPredictionResult(
        spec=spec,
        available=True,
        is_dummy=is_dummy,
        top_predictions=top_predictions,
        all_probabilities=all_probabilities,
    )


def predict_single_model(
    model_key: str,
    image: Image.Image,
    metadata: Optional[Dict[str, Any]] = None,
    top_k: int = 3,
    use_dummy: bool = USE_DUMMY_MODEL,
    image_signature: Optional[str] = None,
    member_results: Optional[Dict[str, ModelPredictionResult]] = None,
) -> ModelPredictionResult:
    """Menjalankan prediksi untuk satu skenario model.

    member_results (opsional, khusus ensemble): hasil anggota yang sudah dihitung agar
    tidak menjalankan ulang model yang sama.
    """
    spec = get_model_spec(model_key)

    if spec.requires_metadata and metadata is None:
        return ModelPredictionResult(
            spec=spec,
            available=False,
            is_dummy=use_dummy,
            top_predictions=[],
            all_probabilities={},
            unavailable_reason="Membutuhkan mode Citra + metadata",
        )

    if spec.is_ensemble:
        return _predict_ensemble(
            spec,
            image,
            metadata,
            top_k=top_k,
            use_dummy=use_dummy,
            image_signature=image_signature or compute_image_signature(image),
            member_results=member_results,
        )

    model_obj = load_model(model_key, use_dummy=use_dummy)
    is_dummy_runtime = use_dummy or isinstance(model_obj, DummyModelHandle)

    try:
        if is_dummy_runtime:
            sig = image_signature or compute_image_signature(image)
            probs = _predict_dummy_probabilities(spec, sig, metadata)
        else:
            probs = _predict_real_probabilities(model_obj, spec, image, metadata)
    finally:
        # Lepas referensi model besar (S1/S2) segera agar RAM aman di Streamlit Cloud (~1 GB);
        # gc.collect() penuh cukup sekali di akhir pipeline (lihat run_inference_pipeline).
        if not should_cache_model(model_key):
            del model_obj

    return _format_prediction_result(
        spec=spec,
        probs=probs,
        top_k=top_k,
        is_dummy=is_dummy_runtime,
    )


def prediction_cache_key(
    file_id: str, mode: str, metadata: Optional[Dict[str, Any]]
) -> tuple:
    """Kunci cache hasil prediksi per sesi: foto + mode + metadata (urutan kunci tidak berpengaruh)."""
    meta = tuple(sorted(metadata.items())) if metadata else None
    return (file_id, mode, meta)


def run_inference_pipeline(
    image: Image.Image,
    mode: str,
    metadata: Optional[Dict[str, Any]] = None,
    use_dummy: bool = USE_DUMMY_MODEL,
    on_progress: Optional[Callable[[str, str], None]] = None,
) -> InferenceBundle:
    """Menjalankan inferensi penuh: Model Utama (Top-3) & Model Pembanding (Top-1).

    Jika mode == 'Citra', metadata secara tegas diabaikan (diset None).
    on_progress(model_key, status) dipanggil dengan status "start", lalu "done" atau
    "skip" (model tidak bisa jalan, mis. butuh metadata) — untuk tampilan progres.
    """
    notify = on_progress or (lambda _key, _status: None)
    effective_metadata: Optional[Dict[str, Any]] = (
        None if mode == MODE_IMAGE_ONLY else metadata
    )

    image_sig = compute_image_signature(image)
    primary_key = get_primary_model_key(mode)
    comparison_keys = get_comparison_model_keys(primary_key)

    # Hitung model non-ensemble terlebih dahulu (probabilitas lengkap tersimpan di
    # all_probabilities), lalu ensemble memakai ulang hasil tersebut.
    ordered_keys = [primary_key, *comparison_keys]
    ordered_keys.sort(key=lambda k: get_model_spec(k).is_ensemble)

    results: Dict[str, ModelPredictionResult] = {}
    for key in ordered_keys:
        notify(key, "start")
        results[key] = predict_single_model(
            model_key=key,
            image=image,
            metadata=effective_metadata,
            top_k=3 if key == primary_key else 1,
            use_dummy=use_dummy,
            image_signature=image_sig,
            member_results=results,
        )
        notify(key, "done" if results[key].available else "skip")

    if any(not should_cache_model(k) for k in ordered_keys if not get_model_spec(k).is_ensemble):
        gc.collect()

    primary_result = results[primary_key]
    comparison_results = [results[key] for key in comparison_keys]

    return InferenceBundle(
        mode=mode,
        metadata_used=effective_metadata,
        is_dummy=primary_result.is_dummy,
        primary=primary_result,
        comparisons=comparison_results,
    )
