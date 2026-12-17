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


S5_MEMBERS = ["S5-resnet50_image", "S5-effb0_concat", "S5-effb0_gated", "S5-swint_concat"]


def test_s5_uses_its_own_four_base_models_without_lgbm():
    # S5 dilatih ulang di s5_ensemble_pretrained.ipynb: 4 base model deep learning sendiri
    # (LightGBM tidak disimpan sebagai model, jadi tidak ikut di app)
    from src.model_registry import MODEL_REGISTRY, load_s5_ensemble_config

    cfg = load_s5_ensemble_config()
    assert cfg["members"] == S5_MEMBERS
    assert cfg["weights"] == {k: 1.0 for k in S5_MEMBERS}
    for key in S5_MEMBERS:
        assert key not in MODEL_REGISTRY  # bukan skenario tersendiri di tabel perbandingan
        assert get_model_spec(key).weight_filename == f"s5_{key.split('-', 1)[1]}.pt"


def _notebook_reference(key, sd):
    """Fusion / SwinFusion persis seperti sel 9 s5_ensemble_pretrained.ipynb (dengan init acak)."""
    import torch.nn as nn
    from torchvision import models

    name = key.split("-", 1)[1]
    backbone, fusion = name.split("_")[0], name.split("_")[1]
    if backbone == "swint":
        return SwinFusion(fusion="concat", n_meta=12, n_cls=10, pretrained=False)

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            if backbone == "resnet50":
                m = models.resnet50(weights=None); D = m.fc.in_features; m.fc = nn.Identity(); self.img = m
            else:
                m = models.efficientnet_b0(weights=None); D = 1280
                self.img = nn.Sequential(m.features, m.avgpool, nn.Flatten(1))
            self.fusion = "none" if fusion == "image" else fusion
            self.drop = nn.Dropout(0.2)
            if self.fusion == "none":
                self.fc = nn.Linear(D, 10)
            else:
                self.meta_mlp = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU())
                if self.fusion == "concat":
                    self.fc = nn.Linear(D + 64, 10)
                else:
                    self.meta_proj = nn.Linear(64, D)
                    self.gate = nn.Sequential(nn.Linear(D + 64, D), nn.Sigmoid())
                    self.fc = nn.Linear(D, 10)

        def forward(self, x, m):
            f = self.drop(self.img(x))
            if self.fusion == "none":
                return self.fc(f)
            mm = self.meta_mlp(m)
            if self.fusion == "concat":
                return self.fc(torch.cat([f, mm], 1))
            g = self.gate(torch.cat([f, mm], 1))
            return self.fc(g * f + (1 - g) * self.meta_proj(mm))

    return Fusion()


@pytest.mark.parametrize("key", S5_MEMBERS)
def test_s5_member_loads_and_matches_notebook_architecture(key):
    spec = get_model_spec(key)
    if not spec.weight_path.exists():
        pytest.skip(f"bobot {spec.weight_filename} tidak tersedia")
    fast = _load_real_pytorch_model(spec)
    assert all(t.device.type == "cpu" for t in [*fast.parameters(), *fast.buffers()])
    sd = torch.load(spec.weight_path, map_location="cpu", weights_only=True)
    ref = _notebook_reference(key, sd)
    ref.load_state_dict(sd)  # strict: nama & bentuk tensor harus identik dengan notebook
    ref.eval()
    size = spec.image_size
    x = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(0))
    m = torch.from_numpy(encode_metadata({"variety": "ADT45", "age": 60})).unsqueeze(0)
    with torch.no_grad():
        torch.testing.assert_close(fast(x, m), ref(x, m), rtol=0, atol=0)


def test_s5_swin_member_follows_notebook_preprocessing():
    # Swin S5: cache 256 px lalu Resize 224, dan TTA flip horizontal saat prediksi
    spec = get_model_spec("S5-swint_concat")
    assert (spec.image_size, spec.pre_resize, spec.tta_flip) == (224, 256, True)
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8))
    got = preprocess_image(img, normalize_imagenet=False, image_size=224, pre_resize=256)
    want = img.resize((256, 256), Image.Resampling.BILINEAR).resize((224, 224), Image.Resampling.BILINEAR)
    np.testing.assert_allclose(got[0].transpose(1, 2, 0), np.asarray(want, np.float32) / 255.0)


def test_s5_prediction_is_mean_of_its_four_members():
    from src.inference import predict_single_model

    if not all(get_model_spec(k).weight_path.exists() for k in S5_MEMBERS):
        pytest.skip("bobot S5 tidak tersedia")
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    meta = {"variety": "ADT45", "age": 60}
    members = {k: predict_single_model(k, img, meta, top_k=10, use_dummy=False) for k in S5_MEMBERS}
    assert all(r.available and not r.is_dummy for r in members.values())
    s5 = predict_single_model("S5", img, meta, top_k=3, use_dummy=False, member_results=members)
    assert not s5.is_dummy
    for cls, p in s5.all_probabilities.items():
        assert p == pytest.approx(np.mean([r.all_probabilities[cls] for r in members.values()]), abs=1e-9)
