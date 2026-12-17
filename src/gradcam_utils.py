"""Utilitas generator Grad-CAM asli (PyTorch hook S3/S2/S1) & fallback heatmap sintetis."""

from __future__ import annotations

import gc
import hashlib
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from src.config import USE_DUMMY_MODEL
from src.inference import preprocess_image
from src.model_registry import (
    DummyModelHandle,
    GRADCAM_MODEL_KEY,
    get_model_spec,
    get_preferred_gradcam_model_key,
    has_real_weight,
    load_model,
    should_cache_model,
)


def _compute_dummy_heatmap(rgb_array: np.ndarray, seed: int) -> np.ndarray:
    """Membuat peta aktivasi 2D sintetis (0.0–1.0) yang realistis dan deterministik."""
    height, width = rgb_array.shape[:2]
    rng = np.random.default_rng(seed)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )

    heatmap = np.zeros((height, width), dtype=np.float32)
    num_blobs = int(rng.integers(2, 4))

    for i in range(num_blobs):
        cx = float(rng.uniform(0.28, 0.72))
        cy = float(rng.uniform(0.26, 0.74))
        sx = float(rng.uniform(0.10, 0.22))
        sy = float(rng.uniform(0.10, 0.24))
        angle = float(rng.uniform(0.0, np.pi))
        weight = 1.0 if i == 0 else float(rng.uniform(0.45, 0.75))

        dx = xx - cx
        dy = yy - cy
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a

        blob = np.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2))
        heatmap += weight * blob

    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    blur_small = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(2.0, width * 0.015))
    blur_large = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(6.0, width * 0.05))
    texture_salience = np.abs(blur_small - blur_large)
    if texture_salience.max() > 1e-6:
        texture_salience /= texture_salience.max()

    heatmap = 0.80 * heatmap + 0.20 * (heatmap * (0.4 + 0.6 * texture_salience))

    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    if h_max - h_min > 1e-6:
        heatmap = (heatmap - h_min) / (h_max - h_min)
    else:
        heatmap = np.zeros_like(heatmap)

    return np.clip(heatmap, 0.0, 1.0)


def _overlay_heatmap(
    rgb_array: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Memadukan heatmap berwarna hangat (JET) di atas citra input RGB."""
    heatmap_uint8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    weight_map = np.clip(heatmap, 0.0, 1.0)[:, :, None]
    effective_alpha = alpha * (0.35 + 0.65 * weight_map)

    blended = (
        rgb_array.astype(np.float32) * (1.0 - effective_alpha)
        + colored_rgb.astype(np.float32) * effective_alpha
    )
    blended_uint8 = np.uint8(np.clip(blended, 0, 255))
    return Image.fromarray(blended_uint8, mode="RGB")


def _find_target_conv_layer(model: object, model_key: str):
    """Menentukan layer konvolusi terakhir untuk ekstraksi Grad-CAM."""
    import torch.nn as nn

    if model_key == "S3" and hasattr(model, "features"):
        return model.features[-1]
    if model_key == "S2" and hasattr(model, "layer4"):
        return model.layer4[-1]

    # Fallback umum (mis. S1 Custom CNN nn.Sequential): ambil Conv2d terakhir
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(f"Tidak menemukan layer Conv2d untuk Grad-CAM pada {model_key}.")
    return last_conv


def _generate_real_gradcam(
    image: Image.Image,
    model_key: str,
    target_class_idx: Optional[int],
) -> Image.Image:
    """Menghitung Grad-CAM asli pada layer konvolusi terakhir model PyTorch (CPU)."""
    import torch

    spec = get_model_spec(model_key)
    model = load_model(model_key, use_dummy=False)
    if isinstance(model, DummyModelHandle):
        raise RuntimeError(f"Bobot asli untuk {model_key} belum tersedia.")

    model.eval()
    target_layer = _find_target_conv_layer(model, model_key)

    rgb_image = image.convert("RGB")
    rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    orig_h, orig_w = rgb_array.shape[:2]

    x_np = preprocess_image(
        rgb_image, normalize_imagenet=spec.normalize_imagenet, image_size=spec.image_size
    )
    x_tensor = torch.from_numpy(x_np)

    feats: dict = {}
    grads: dict = {}

    def fwd_hook(_module, _inp, out):
        feats["val"] = out
        out.register_hook(lambda g: grads.__setitem__("val", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x_tensor)
            cls_idx = int(logits.argmax(dim=1).item()) if target_class_idx is None else int(target_class_idx)
            logits[0, cls_idx].backward()

        activations = feats["val"].detach()[0]  # (C, H, W)
        gradients = grads["val"].detach()[0]    # (C, H, W)
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=0))
        cam = cam / (cam.max() + 1e-8)
        cam_np = cam.cpu().numpy().astype(np.float32)
    finally:
        handle.remove()
        if not should_cache_model(model_key):
            del model
            gc.collect()

    cam_resized = cv2.resize(cam_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    return _overlay_heatmap(rgb_array, cam_resized, alpha=0.45)


def generate_gradcam(
    image: Image.Image,
    model_key: str = GRADCAM_MODEL_KEY,
    target_class_idx: Optional[int] = None,
    use_dummy: bool = USE_DUMMY_MODEL,
) -> Image.Image:
    """Menghasilkan citra overlay Grad-CAM dari citra input.

    - Jika model asli tersedia (prioritas S3 EfficientNet-B0, fallback S2/S1),
      menghitung Grad-CAM asli dengan PyTorch hook.
    - Jika mode Dummy aktif atau belum ada bobot CNN asli di models/, menghasilkan
      heatmap sintetis deterministik.
    """
    active_real_key = None if use_dummy else (
        model_key
        if has_real_weight(model_key)
        else get_preferred_gradcam_model_key(use_dummy=False)
    )

    if active_real_key is not None:
        return _generate_real_gradcam(
            image=image,
            model_key=active_real_key,
            target_class_idx=target_class_idx,
        )

    rgb_image = image.convert("RGB")
    rgb_array = np.asarray(rgb_image, dtype=np.uint8)

    thumb = rgb_image.resize((96, 96), Image.Resampling.BILINEAR)
    digest = hashlib.sha256(
        thumb.tobytes() + f"|{model_key}|{target_class_idx}".encode("utf-8")
    ).digest()
    seed = int.from_bytes(digest[:4], byteorder="big", signed=False)

    heatmap = _compute_dummy_heatmap(rgb_array, seed=seed)
    return _overlay_heatmap(rgb_array, heatmap, alpha=0.48)
