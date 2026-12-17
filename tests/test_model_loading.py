"""Loader cepat (tanpa inisialisasi acak) harus menghasilkan model yang identik."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.architectures import EffFusion, SwinFusion, build_s1_cnn, build_s2_resnet50, build_s3_efficientnet_b0
from src.inference import encode_metadata, preprocess_image
from src.model_registry import _load_real_pytorch_model, get_model_spec, load_s4_metadata_config


def _reference_model(key):
    """Cara lama: bangun model biasa (dengan init acak), lalu load_state_dict."""
    spec = get_model_spec(key)
    ckpt = torch.load(spec.weight_path, map_location="cpu", weights_only=True)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if key == "S1":
        model = build_s1_cnn(10)
    elif key == "S2":
        model = build_s2_resnet50(10, pretrained=False, dropout=0.3)
    elif key == "S3":
        model = build_s3_efficientnet_b0(10, pretrained=False, dropout=0.3)
    else:
        cfg = load_s4_metadata_config()
        if any(k.startswith("enc.") for k in sd):
            model = SwinFusion(fusion="concat", n_meta=int(cfg["n_meta"]), n_cls=10, pretrained=False)
        else:
            fusion = cfg.get("fusion") or ("gated" if any(k.startswith("gate.") for k in sd) else "concat")
            model = EffFusion(fusion=fusion, n_meta=int(cfg["n_meta"]), n_cls=10, pretrained=False)
    model.load_state_dict(sd)
    return model.eval()


def _logits(model, key):
    spec = get_model_spec(key)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    x = torch.from_numpy(
        preprocess_image(img, normalize_imagenet=spec.normalize_imagenet, image_size=spec.image_size)
    )
    with torch.no_grad():
        if key == "S4":
            m = torch.from_numpy(encode_metadata({"variety": "ADT45", "age": 60})).unsqueeze(0)
            return model(x, m)
        return model(x)


@pytest.mark.parametrize("key", ["S1", "S2", "S3", "S4"])
def test_fast_loader_matches_reference(key):
    spec = get_model_spec(key)
    if not spec.weight_path.exists():
        pytest.skip(f"bobot {spec.weight_filename} tidak tersedia")
    fast = _load_real_pytorch_model(spec)
    # Tidak boleh ada parameter/buffer yang tertinggal di device "meta"
    assert all(t.device.type == "cpu" for t in [*fast.parameters(), *fast.buffers()])
    assert not fast.training
    ref = _reference_model(key)
    # Grad-CAM butuh gradien: status requires_grad harus sama dengan cara lama
    assert [p.requires_grad for p in fast.parameters()] == [p.requires_grad for p in ref.parameters()]
    torch.testing.assert_close(_logits(fast, key), _logits(_reference_model(key), key), rtol=0, atol=0)



def test_warmup_starts_once_and_preloads_cached_models():
    from src.model_registry import _load_model_cached, start_warmup

    first = start_warmup()
    assert start_warmup() is first  # satu thread per proses server, bukan per kunjungan
    first.join(timeout=120)
    assert not first.is_alive()
    # Model yang ditahan di cache (S3/S4) sudah termuat -> prediksi pertama tidak menunggu
    s3 = get_model_spec("S3")
    if s3.weight_path.exists():
        t0 = __import__("time").perf_counter()
        _load_model_cached("S3", False, s3.weight_path.stat().st_mtime)
        assert __import__("time").perf_counter() - t0 < 0.05


def test_prediction_cache_key_separates_inputs():
    from src.inference import prediction_cache_key

    a = prediction_cache_key("leaf.jpg:7", "Citra", None)
    assert a == prediction_cache_key("leaf.jpg:7", "Citra", None)
    assert a != prediction_cache_key("leaf.jpg:7", "Citra + metadata", {"variety": "IR20", "age": 60})
    m1 = prediction_cache_key("leaf.jpg:7", "Citra + metadata", {"variety": "IR20", "age": 60})
    assert m1 == prediction_cache_key("leaf.jpg:7", "Citra + metadata", {"age": 60, "variety": "IR20"})
    assert m1 != prediction_cache_key("leaf.jpg:7", "Citra + metadata", {"variety": "IR20", "age": 61})
    assert a != prediction_cache_key("other.jpg:7", "Citra", None)


def test_s1_label_matches_trained_weights_and_deck():
    # s1_best.pt dilatih dengan augmentasi + WeightedRandomSampler (bukan baseline mentah)
    from src.model_registry import MODEL_REGISTRY

    spec = MODEL_REGISTRY["S1"]
    assert spec.name == "CNN + aug + sampler"
    assert "Baseline" not in spec.display_name


def test_s4_is_swin_t_concat_checkpoint_at_224():
    # S4 = Swin-T (timm) + fusi concat, dilatih di 224 px (S4d_swin_30epoch)
    spec = get_model_spec("S4")
    assert spec.weight_filename == "s4_swint_concat.pt"
    assert spec.image_size == 224
    x = preprocess_image(Image.new("RGB", (300, 200)), normalize_imagenet=True, image_size=spec.image_size)
    assert x.shape == (1, 3, 224, 224)
    if not spec.weight_path.exists():
        pytest.skip(f"bobot {spec.weight_filename} tidak tersedia")
    model = _load_real_pytorch_model(spec)
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 224, 224), torch.zeros(1, 12))
    assert tuple(out.shape) == (1, 10)
