"""Definisi arsitektur PyTorch yang identik dengan notebook S1–S4 Paddy Doctor.

Dipakai bersama oleh script training lokal (train_s1_to_s4.py) dan pipeline
inferensi web (src/model_registry.py, src/inference.py, src/gradcam_utils.py)
agar state_dict (.pt) selalu 100% cocok.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _s1_block(cin: int, cout: int, n_convs: int, pool: int) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for i in range(n_convs):
        layers += [
            nn.Conv2d(cin if i == 0 else cout, cout, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(cout),
        ]
    return layers + [nn.MaxPool2d(pool), nn.Dropout(0.25)]


def build_s1_cnn(num_classes: int = 10) -> nn.Module:
    """S1 — Custom CNN Baseline (identik dengan baseline.ipynb & S1_baseline_preprocess_aug.ipynb).

    Input: 3 x 256 x 256 (skala [0, 1], tanpa normalisasi ImageNet) -> peta fitur 128 x 21 x 21.
    """
    return nn.Sequential(
        *_s1_block(3, 32, 1, 3),
        *_s1_block(32, 64, 2, 2),
        *_s1_block(64, 128, 2, 2),
        nn.Flatten(),
        nn.Linear(128 * 21 * 21, 1024),
        nn.ReLU(),
        nn.BatchNorm1d(1024),
        nn.Dropout(0.5),
        nn.Linear(1024, num_classes),
    )


def build_s2_resnet50(
    num_classes: int = 10,
    pretrained: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """S2 — ResNet-50 (identik dengan S2_ResNet.ipynb).

    Input: 3 x 256 x 256 (normalisasi ImageNet).
    """
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_s3_efficientnet_b0(
    num_classes: int = 10,
    pretrained: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """S3 — EfficientNet-B0 (identik dengan S3_EfficientNet.ipynb).

    Input: 3 x 256 x 256 (normalisasi ImageNet). Target layer Grad-CAM: model.features[-1].
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


class EffFusion(nn.Module):
    """S4 — Fusi Multimodal EfficientNet-B0 + Metadata (identik dengan S4b_fusi_effnet_resep_S3.ipynb).

    Input citra: 3 x 256 x 256 (normalisasi ImageNet).
    Input metadata: vektor 12 dimensi = [10 one-hot variety terurut alfabetis, z-score age, missing_flag].
    """

    def __init__(
        self,
        fusion: str,
        n_meta: int,
        n_cls: int = 10,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        self.fusion = fusion
        dim = 1280
        self.drop = nn.Dropout(0.2)

        if fusion == "none":
            self.fc = nn.Linear(dim, n_cls)
        else:
            self.meta_mlp = nn.Sequential(
                nn.Linear(n_meta, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            if fusion == "concat":
                self.fc = nn.Linear(dim + 64, n_cls)
            elif fusion == "gated":
                self.meta_proj = nn.Linear(64, dim)
                self.gate = nn.Sequential(nn.Linear(dim + 64, dim), nn.Sigmoid())
                self.fc = nn.Linear(dim, n_cls)
            else:
                raise ValueError(f"Mode fusion tidak dikenal: {fusion}")

        self.last_gate = None

    def img_feats(self, fmap: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.avgpool(fmap), 1)

    def head(self, feat: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        feat = self.drop(feat)
        if self.fusion == "none":
            return self.fc(feat)
        meta_emb = self.meta_mlp(meta)
        if self.fusion == "concat":
            return self.fc(torch.cat([feat, meta_emb], dim=1))
        gate = self.gate(torch.cat([feat, meta_emb], dim=1))
        self.last_gate = gate.detach()
        return self.fc(gate * feat + (1.0 - gate) * self.meta_proj(meta_emb))

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        return self.head(self.img_feats(self.features(x)), meta)


class SwinFusion(nn.Module):
    """S4 — Fusi Multimodal Swin-T + Metadata (identik dengan FusionNet di S4d_swin_30epoch.ipynb).

    Encoder: timm swin_tiny_patch4_window7_224 tanpa head (num_classes=0), input 3 x 224 x 224.
    Fusi concat: [proyeksi citra 256-d, MLP metadata 64-d] -> LayerNorm -> Dropout -> Linear.
    Input metadata: vektor 12 dimensi = [10 one-hot variety terurut alfabetis, z-score age, missing_flag].
    """

    def __init__(
        self,
        fusion: str = "concat",
        n_meta: int = 12,
        n_cls: int = 10,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if fusion != "concat":
            raise ValueError(f"SwinFusion hanya mendukung fusion='concat', bukan '{fusion}'")
        import timm

        self.fusion = fusion
        self.enc = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0)
        dim = self.enc.num_features  # 768
        self.img_proj = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.2))
        self.meta_mlp = nn.Sequential(
            nn.Linear(n_meta, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.GELU()
        )
        self.head = nn.Sequential(nn.LayerNorm(256 + 64), nn.Dropout(0.3), nn.Linear(256 + 64, n_cls))
        self.last_gate = None

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        feats = self.enc(x)
        z = torch.cat([self.img_proj(feats), self.meta_mlp(meta)], dim=1)
        return self.head(z)


class S5Fusion(nn.Module):
    """S5 — base model CNN (identik dengan kelas Fusion di s5_ensemble_pretrained.ipynb).

    Backbone ResNet-50 atau EfficientNet-B0 disimpan di ``self.img``; fusion "none" (citra saja),
    "concat", atau "gated" dengan metadata 12 dimensi. Input citra 3 x 256 x 256 (normalisasi ImageNet).
    """

    def __init__(self, backbone: str, fusion: str, n_meta: int = 12, n_cls: int = 10) -> None:
        super().__init__()
        if backbone == "resnet50":
            base = models.resnet50(weights=None)
            dim = base.fc.in_features
            base.fc = nn.Identity()
            self.img = base
        elif backbone == "effb0":
            base = models.efficientnet_b0(weights=None)
            dim = 1280
            self.img = nn.Sequential(base.features, base.avgpool, nn.Flatten(1))
        else:
            raise ValueError(f"Backbone S5 tidak dikenal: {backbone}")

        self.fusion = fusion
        self.drop = nn.Dropout(0.2)
        if fusion == "none":
            self.fc = nn.Linear(dim, n_cls)
        else:
            self.meta_mlp = nn.Sequential(
                nn.Linear(n_meta, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU()
            )
            if fusion == "concat":
                self.fc = nn.Linear(dim + 64, n_cls)
            elif fusion == "gated":
                self.meta_proj = nn.Linear(64, dim)
                self.gate = nn.Sequential(nn.Linear(dim + 64, dim), nn.Sigmoid())
                self.fc = nn.Linear(dim, n_cls)
            else:
                raise ValueError(f"Mode fusion tidak dikenal: {fusion}")
        self.last_gate = None

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        feat = self.drop(self.img(x))
        if self.fusion == "none":
            return self.fc(feat)
        meta_emb = self.meta_mlp(meta)
        if self.fusion == "concat":
            return self.fc(torch.cat([feat, meta_emb], dim=1))
        gate = self.gate(torch.cat([feat, meta_emb], dim=1))
        self.last_gate = gate.detach()
        return self.fc(gate * feat + (1.0 - gate) * self.meta_proj(meta_emb))
