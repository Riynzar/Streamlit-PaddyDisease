"""Runner training lokal GPU (CUDA) untuk skenario S1–S4 dan ekspor bobot ke models/.

Mengikuti resep persis dari notebook:
- notebooks/S1_baseline_preprocess_aug.ipynb -> models/s1_best.pt
- notebooks/S2_ResNet.ipynb                  -> models/s2_best.pt
- notebooks/S3_EfficientNet.ipynb            -> models/s3_best.pt
- notebooks/S4b_fusi_effnet_resep_S3.ipynb   -> models/s4_best.pt (terbaik antara concat & gated)

Semua artefak run (splits.csv, val_probs.npy, test_probs.npy, val_ids.csv, test_ids.csv,
metrics.json, tabular_preprocess.json) disimpan di paddy-work/ sehingga siap langsung
dipakai saat S5 (Ensemble Heterogen) menyusul.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from src.architectures import (
    EffFusion,
    build_s1_cnn,
    build_s2_resnet50,
    build_s3_efficientnet_b0,
)

# ===== Konfigurasi Global (identik dengan notebook S1–S4) =====
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("PADDY_DATA_ROOT", r"c:\ntar dipindah\KULIAH\damin\paddy-disease-classification"))
WORK = PROJECT_ROOT / "paddy-work"
RUNS_DIR = WORK / "runs"
MODELS_DIR = PROJECT_ROOT / "models"

SIZE = 256
SEED = 42
EPOCHS = 30
BATCH = 32
SAMPLER_POWER = 1.0
META_DROPOUT = 0.25
NUM_WORKERS = 6  # ThreadPoolExecutor dalam 1 proses (aman RAM & pagefile Windows)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MINORITY_CLASSES = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ThreadedBatchLoader:
    """Prefetcher multi-thread dalam satu proses untuk Windows (hemat RAM, bebas spawn DLL error)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        sampler: Optional[Any] = None,
        max_workers: int = NUM_WORKERS,
        prefetch: int = 3,
        pin_memory: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.sampler = sampler
        self.max_workers = max_workers
        self.prefetch = prefetch
        self.pin_memory = pin_memory

    def __iter__(self):
        indices = list(self.sampler) if self.sampler is not None else list(range(len(self.dataset)))
        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            queue: deque = deque()
            batch_iter = iter(batches)

            def enqueue_next() -> None:
                b = next(batch_iter, None)
                if b is not None:
                    queue.append([ex.submit(self.dataset.__getitem__, idx) for idx in b])

            for _ in range(self.prefetch):
                enqueue_next()

            while queue:
                futs = queue.popleft()
                items = [f.result() for f in futs]
                enqueue_next()
                batch = torch.utils.data.default_collate(items)
                if self.pin_memory:
                    batch = [t.pin_memory() if isinstance(t, torch.Tensor) else t for t in batch]
                yield batch


class ImageOnlyDataset(Dataset):
    def __init__(self, paths: List[str], labels: List[int], transform: Any) -> None:
        self.paths = paths
        self.y = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.y[idx]


class MultimodalDataset(Dataset):
    def __init__(self, paths: List[str], meta: np.ndarray, labels: List[int], transform: Any) -> None:
        self.paths = paths
        self.meta = meta
        self.y = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), torch.from_numpy(self.meta[idx]), int(self.y[idx])


def _md5_file(path_str: str) -> str:
    with open(path_str, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def prepare_dataset() -> Dict[str, Any]:
    """Menyiapkan split terkunci, dedup MD5, statistik warna & metadata tabular (tanpa cache PNG agar hemat disk)."""
    WORK.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_img_root = DATA_ROOT / "train_images"
    if not train_img_root.is_dir():
        raise FileNotFoundError(f"Folder train_images tidak ditemukan di {DATA_ROOT}")

    csv_path = DATA_ROOT / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv tidak ditemukan di {DATA_ROOT}")

    paths = {f.name: f for f in train_img_root.rglob("*.jpg")}
    df = pd.read_csv(csv_path)
    missing = df[~df["image_id"].isin(paths)]
    if len(missing) > 0:
        raise FileNotFoundError(f"Ada {len(missing)} citra di train.csv yang tidak ditemukan di {train_img_root}")

    df["path"] = df["image_id"].map(lambda i: str(paths[i]))
    print(f"[DATA] Total citra dimuat: {len(df)}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        df["md5"] = list(ex.map(_md5_file, df["path"]))
    print(f"[DATA] Audit MD5 selesai ({time.time() - t0:.1f}s) | duplikat eksak: {int(df['md5'].duplicated().sum())}", flush=True)

    classes = sorted(df["label"].unique().tolist())
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})

    split_file = WORK / "splits.csv"
    if split_file.exists():
        sp = pd.read_csv(split_file)[["image_id", "split"]]
        print(f"[DATA] Memakai split terkunci: {split_file}", flush=True)
    else:
        tr, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
        va, te = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
        sp = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])[
            ["image_id", "split"]
        ]
        sp.to_csv(split_file, index=False)
        print(f"[DATA] Split baru disimpan ke: {split_file}", flush=True)

    df = df.merge(sp, on="image_id").sort_values("image_id").reset_index(drop=True)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    n_before = len(train_df)
    eval_md5s = set(val_df["md5"]).union(set(test_df["md5"]))
    leak_mask = train_df["md5"].isin(eval_md5s)
    n_leak = int(leak_mask.sum())
    train_df = train_df[~leak_mask].reset_index(drop=True)

    dup_mask = train_df["md5"].duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    train_df = train_df[~dup_mask].reset_index(drop=True)
    print(
        f"[DATA] Train {n_before} -> {len(train_df)} (buang {n_leak} leak + {n_dup} duplikat) | "
        f"Val {len(val_df)} | Test {len(test_df)}",
        flush=True,
    )

    # Statistik mean/std warna train untuk border fill augmentasi
    stats_file = WORK / "train_norm_stats.json"
    if stats_file.exists():
        norm_stats = json.loads(stats_file.read_text(encoding="utf-8"))
        train_mean = norm_stats["mean"]
    else:
        ch_sum = np.zeros(3, dtype=np.float64)
        ch_sq = np.zeros(3, dtype=np.float64)
        n_pix = 0
        for p in train_df["path"]:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
            ch_sum += arr.sum(axis=(0, 1))
            ch_sq += (arr ** 2).sum(axis=(0, 1))
            n_pix += arr.shape[0] * arr.shape[1]
        mean = ch_sum / n_pix
        std = np.sqrt(np.maximum(ch_sq / n_pix - mean ** 2, 1e-12))
        train_mean = [round(float(x), 6) for x in mean]
        train_std = [round(float(x), 6) for x in std]
        stats_file.write_text(
            json.dumps({"mean": train_mean, "std": train_std, "size": SIZE, "n_train": len(train_df)}, indent=2),
            encoding="utf-8",
        )
    fill_rgb = tuple(int(round(c * 255)) for c in train_mean)
    print(f"[DATA] fill_rgb = {fill_rgb}", flush=True)

    # Statistik tabular (train-only) untuk S4 & S5
    varieties = sorted(train_df["variety"].unique().tolist())
    tab_stats = {
        "varieties": varieties,
        "variety_to_idx": {v: i for i, v in enumerate(varieties)},
        "age_mean": float(train_df["age"].mean()),
        "age_std": float(train_df["age"].std(ddof=0)),
        "age_min": float(train_df["age"].min()),
        "age_max": float(train_df["age"].max()),
    }
    (WORK / "tabular_preprocess.json").write_text(json.dumps(tab_stats, indent=2), encoding="utf-8")

    # Sample weights untuk WeightedRandomSampler
    train_counts = np.bincount(train_df["label_idx"].values, minlength=len(classes))
    inv_weights = 1.0 / (train_counts.astype(np.float64) ** SAMPLER_POWER)
    sample_weights = torch.as_tensor(inv_weights[train_df["label_idx"].values], dtype=torch.double)

    split_fp = hashlib.md5(",".join(test_df["image_id"]).encode()).hexdigest()[:12]

    return {
        "classes": classes,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "fill_rgb": fill_rgb,
        "tab_stats": tab_stats,
        "sample_weights": sample_weights,
        "n_leak": n_leak,
        "n_dup": n_dup,
        "split_fp": split_fp,
    }


def make_image_transforms(fill_rgb: Tuple[int, int, int], normalize_imagenet: bool):
    train_ops = [
        T.Resize((SIZE, SIZE)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.8, 1.2),
            shear=5,
            interpolation=T.InterpolationMode.BILINEAR,
            fill=fill_rgb,
        ),
        T.ToTensor(),
    ]
    eval_ops = [T.Resize((SIZE, SIZE)), T.ToTensor()]
    if normalize_imagenet:
        train_ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        eval_ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(train_ops), T.Compose(eval_ops)


def build_meta_matrix(df: pd.DataFrame, tab_stats: Dict[str, Any]) -> np.ndarray:
    varieties = tab_stats["varieties"]
    age_mean = tab_stats["age_mean"]
    age_std = tab_stats["age_std"]
    oh = np.stack([(df["variety"] == v).values for v in varieties], axis=1).astype(np.float32)
    age = ((df["age"].values - age_mean) / age_std).astype(np.float32)[:, None]
    missing_flag = np.zeros((len(df), 1), dtype=np.float32)
    return np.hstack([oh, age, missing_flag])


def compute_eval_metrics(y_true: np.ndarray, probs: np.ndarray, classes: List[str]) -> Dict[str, float]:
    y_pred = probs.argmax(1)
    minor_idx = [classes.index(c) for c in MINORITY_CLASSES]
    f1_per_cls = f1_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    rec_per_cls = recall_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "minority_3class_f1": float(f1_per_cls[minor_idx].mean()),
        "minority_3class_recall": float(rec_per_cls[minor_idx].mean()),
    }


def drop_meta_batch(m: torch.Tensor, p: float) -> torch.Tensor:
    mask = torch.rand(m.shape[0], device=m.device) < p
    out = m.clone()
    out[mask] = 0.0
    out[mask, -1] = 1.0
    return out


def missing_meta_batch(m: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(m)
    out[:, -1] = 1.0
    return out


@torch.no_grad()
def predict_image_model(model: nn.Module, loader: DataLoader, device: str, use_amp: bool) -> np.ndarray:
    model.eval()
    preds = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        preds.append(logits.float().softmax(1).cpu())
    return torch.cat(preds).numpy()


@torch.no_grad()
def predict_multimodal_model(
    model: EffFusion,
    loader: DataLoader,
    device: str,
    use_amp: bool,
    meta_mode: str = "full",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    model.eval()
    preds, gates = [], []
    for x, m, _ in loader:
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        if meta_mode == "missing":
            m = missing_meta_batch(m)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x, m)
        preds.append(logits.float().softmax(1).cpu())
        if model.fusion == "gated" and model.last_gate is not None:
            gates.append(model.last_gate.float().mean(1).cpu())
    return torch.cat(preds).numpy(), (torch.cat(gates).numpy() if gates else None)


def train_image_scenario(
    scenario_key: str,
    run_name: str,
    model_builder,
    lr: float,
    optimizer_type: str,
    use_cosine: bool,
    normalize_imagenet: bool,
    use_amp: bool,
    data: Dict[str, Any],
    device: str,
) -> Dict[str, Any]:
    out_dir = RUNS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pt"
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and best_ckpt.exists():
        print(f"\n[{scenario_key} / {run_name}] Sudah ada checkpoint & metrics -> dilewati.", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    print(f"\n{'=' * 72}", flush=True)
    print(f"[{scenario_key}] Memulai training: {run_name} | LR={lr} | AMP={use_amp} | Norm={normalize_imagenet}", flush=True)
    print(f"{'=' * 72}", flush=True)

    classes = data["classes"]
    train_df, val_df, test_df = data["train_df"], data["val_df"], data["test_df"]
    train_tf, eval_tf = make_image_transforms(data["fill_rgb"], normalize_imagenet=normalize_imagenet)

    seed_everything(SEED)
    sampler = WeightedRandomSampler(
        weights=data["sample_weights"],
        num_samples=len(train_df),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = ThreadedBatchLoader(
        ImageOnlyDataset(train_df["path"].tolist(), train_df["label_idx"].tolist(), train_tf),
        batch_size=BATCH,
        sampler=sampler,
        pin_memory=(device == "cuda"),
    )
    val_loader = ThreadedBatchLoader(
        ImageOnlyDataset(val_df["path"].tolist(), val_df["label_idx"].tolist(), eval_tf),
        batch_size=BATCH,
        sampler=None,
        pin_memory=(device == "cuda"),
    )
    test_loader = ThreadedBatchLoader(
        ImageOnlyDataset(test_df["path"].tolist(), test_df["label_idx"].tolist(), eval_tf),
        batch_size=BATCH,
        sampler=None,
        pin_memory=(device == "cuda"),
    )

    seed_everything(SEED)
    model = model_builder().to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{scenario_key}] Parameter: {n_params_m:.2f}M | device={device}", flush=True)

    seed_everything(SEED)
    if optimizer_type == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS) if use_cosine else None
    loss_fn = nn.CrossEntropyLoss()
    amp_active = use_amp and (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    y_val = val_df["label_idx"].values
    y_test = test_df["label_idx"].values

    hist = []
    best_val_acc, best_val_f1, best_epoch = 0.0, 0.0, 0
    t_start = time.time()

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if amp_active:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(y)

        if scheduler is not None:
            scheduler.step()

        val_probs = predict_image_model(model, val_loader, device, amp_active)
        val_pred = val_probs.argmax(1)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        ep_loss = total_loss / len(train_df)
        ep_sec = time.time() - ep_t0
        hist.append({"epoch": ep, "train_loss": ep_loss, "val_acc": val_acc, "val_macro_f1": val_f1, "epoch_sec": round(ep_sec, 2)})

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_f1 > best_val_f1):
            best_val_acc, best_val_f1, best_epoch = val_acc, val_f1, ep
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"[{scenario_key}] Ep {ep:2d}/{EPOCHS} | loss={ep_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_f1={val_f1:.4f} | best={best_val_acc:.4f}@ep{best_epoch} ({ep_sec:.1f}s)",
            flush=True,
        )

    train_min = (time.time() - t_start) / 60.0
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

    # Evaluasi best checkpoint pada val & test
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_probs = predict_image_model(model, val_loader, device, amp_active)
    test_probs = predict_image_model(model, test_loader, device, amp_active)

    np.save(out_dir / "val_probs.npy", val_probs)
    np.save(out_dir / "test_probs.npy", test_probs)
    val_df[["image_id", "label_idx"]].to_csv(out_dir / "val_ids.csv", index=False)
    test_df[["image_id", "label_idx"]].to_csv(out_dir / "test_ids.csv", index=False)

    test_m = compute_eval_metrics(y_test, test_probs, classes)
    result = {
        "scenario": scenario_key,
        "run_name": run_name,
        "num_params_m": round(n_params_m, 2),
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "train_minutes": round(train_min, 2),
        "best_val_acc": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "test_acc": test_m["acc"],
        "test_macro_f1": test_m["macro_f1"],
        "test_weighted_f1": test_m["weighted_f1"],
        "minority_3class_f1": test_m["minority_3class_f1"],
        "minority_3class_recall": test_m["minority_3class_recall"],
        "split_fingerprint": data["split_fp"],
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{scenario_key}] SELESAI ({train_min:.2f} mnt) -> "
        f"Test Acc={result['test_acc']:.4f} | Macro-F1={result['test_macro_f1']:.4f} | "
        f"Minority3-F1={result['minority_3class_f1']:.4f}",
        flush=True,
    )

    del model, train_loader, val_loader, test_loader
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def train_s4_variant(fusion: str, data: Dict[str, Any], device: str) -> Dict[str, Any]:
    run_name = f"s4_s3r_effb0_{fusion}"
    out_dir = RUNS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pt"
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and best_ckpt.exists():
        print(f"\n[S4 / {run_name}] Sudah ada checkpoint & metrics -> dilewati.", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    print(f"\n{'=' * 72}", flush=True)
    print(f"[S4] Memulai training multimodal: {run_name} (fusion={fusion})", flush=True)
    print(f"{'=' * 72}", flush=True)

    classes = data["classes"]
    train_df, val_df, test_df = data["train_df"], data["val_df"], data["test_df"]
    tab_stats = data["tab_stats"]
    n_meta = len(tab_stats["varieties"]) + 2

    m_train = build_meta_matrix(train_df, tab_stats)
    m_val = build_meta_matrix(val_df, tab_stats)
    m_test = build_meta_matrix(test_df, tab_stats)

    train_tf, eval_tf = make_image_transforms(data["fill_rgb"], normalize_imagenet=True)
    seed_everything(SEED)
    sampler = WeightedRandomSampler(
        weights=data["sample_weights"],
        num_samples=len(train_df),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = ThreadedBatchLoader(
        MultimodalDataset(train_df["path"].tolist(), m_train, train_df["label_idx"].tolist(), train_tf),
        batch_size=BATCH,
        sampler=sampler,
        pin_memory=(device == "cuda"),
    )
    val_loader = ThreadedBatchLoader(
        MultimodalDataset(val_df["path"].tolist(), m_val, val_df["label_idx"].tolist(), eval_tf),
        batch_size=BATCH,
        sampler=None,
        pin_memory=(device == "cuda"),
    )
    test_loader = ThreadedBatchLoader(
        MultimodalDataset(test_df["path"].tolist(), m_test, test_df["label_idx"].tolist(), eval_tf),
        batch_size=BATCH,
        sampler=None,
        pin_memory=(device == "cuda"),
    )

    seed_everything(SEED)
    model = EffFusion(fusion=fusion, n_meta=n_meta, n_cls=len(classes), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()
    amp_active = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    y_val = val_df["label_idx"].values
    y_test = test_df["label_idx"].values

    hist = []
    best_val_acc, best_val_f1, best_epoch = 0.0, 0.0, 0
    t_start = time.time()

    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        for x, m, y in train_loader:
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = drop_meta_batch(m, META_DROPOUT)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_active):
                loss = loss_fn(model(x, m), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * len(y)

        sched.step()
        pv, _ = predict_multimodal_model(model, val_loader, device, amp_active)
        val_acc = float(accuracy_score(y_val, pv.argmax(1)))
        val_f1 = float(f1_score(y_val, pv.argmax(1), average="macro"))
        ep_loss = total_loss / len(train_df)
        ep_sec = time.time() - ep_t0
        hist.append({"epoch": ep, "train_loss": ep_loss, "val_acc": val_acc, "val_macro_f1": val_f1, "epoch_sec": round(ep_sec, 2)})

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_f1 > best_val_f1):
            best_val_acc, best_val_f1, best_epoch = val_acc, val_f1, ep
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"[S4-{fusion}] Ep {ep:2d}/{EPOCHS} | loss={ep_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_f1={val_f1:.4f} | best={best_val_acc:.4f}@ep{best_epoch} ({ep_sec:.1f}s)",
            flush=True,
        )

    train_min = (time.time() - t_start) / 60.0
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    pv, _ = predict_multimodal_model(model, val_loader, device, amp_active, "full")
    pt, gate = predict_multimodal_model(model, test_loader, device, amp_active, "full")
    pv0, _ = predict_multimodal_model(model, val_loader, device, amp_active, "missing")
    pt0, _ = predict_multimodal_model(model, test_loader, device, amp_active, "missing")

    np.save(out_dir / "val_probs.npy", pv)
    np.save(out_dir / "test_probs.npy", pt)
    np.save(out_dir / "val_probs_nometa.npy", pv0)
    np.save(out_dir / "test_probs_nometa.npy", pt0)
    val_df[["image_id", "label_idx"]].to_csv(out_dir / "val_ids.csv", index=False)
    test_df[["image_id", "label_idx"]].to_csv(out_dir / "test_ids.csv", index=False)
    if gate is not None:
        np.save(out_dir / "test_gate.npy", gate)

    full_m = compute_eval_metrics(y_test, pt, classes)
    nometa_m = compute_eval_metrics(y_test, pt0, classes)
    result = {
        "scenario": "S4",
        "run_name": run_name,
        "fusion": fusion,
        "meta_dropout": META_DROPOUT,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "train_minutes": round(train_min, 2),
        "best_val_acc": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "test_acc": full_m["acc"],
        "test_macro_f1": full_m["macro_f1"],
        "test_weighted_f1": full_m["weighted_f1"],
        "minority_3class_f1": full_m["minority_3class_f1"],
        "minority_3class_recall": full_m["minority_3class_recall"],
        "test_nometa_acc": nometa_m["acc"],
        "test_nometa_macro_f1": nometa_m["macro_f1"],
        "split_fingerprint": data["split_fp"],
    }
    if gate is not None:
        result["test_gate_mean"] = float(gate.mean())
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"[S4-{fusion}] SELESAI ({train_min:.2f} mnt) -> "
        f"Test Acc={result['test_acc']:.4f} | Macro-F1={result['test_macro_f1']:.4f} | "
        f"NoMeta Macro-F1={result['test_nometa_macro_f1']:.4f}",
        flush=True,
    )

    del model, train_loader, val_loader, test_loader
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] PyTorch {torch.__version__} | device={device}", flush=True)
    if device == "cuda":
        print(f"[ENV] GPU: {torch.cuda.get_device_name(0)}", flush=True)
        torch.backends.cudnn.benchmark = True

    data = prepare_dataset()
    n_classes = len(data["classes"])

    # 1. S1 — Custom CNN Baseline (Preprocess + Aug + WeightedRandomSampler)
    r_s1 = train_image_scenario(
        scenario_key="S1",
        run_name="s1_preprocess_aug_imbalance",
        model_builder=lambda: build_s1_cnn(num_classes=n_classes),
        lr=1e-3,
        optimizer_type="adam",
        use_cosine=False,
        normalize_imagenet=False,
        use_amp=False,
        data=data,
        device=device,
    )

    # 2. S2 — ResNet-50 (Preprocess + Aug + WeightedRandomSampler + AMP)
    r_s2 = train_image_scenario(
        scenario_key="S2",
        run_name="s2_resnet50_preprocess_aug_imbalance",
        model_builder=lambda: build_s2_resnet50(num_classes=n_classes, pretrained=True, dropout=0.3),
        lr=3e-4,
        optimizer_type="adamw",
        use_cosine=True,
        normalize_imagenet=True,
        use_amp=True,
        data=data,
        device=device,
    )

    # 3. S3 — EfficientNet-B0 (Preprocess + Aug + WeightedRandomSampler + AMP)
    r_s3 = train_image_scenario(
        scenario_key="S3",
        run_name="efficientnet_b0_preprocess_aug_imbalance",
        model_builder=lambda: build_s3_efficientnet_b0(num_classes=n_classes, pretrained=True, dropout=0.3),
        lr=3e-4,
        optimizer_type="adamw",
        use_cosine=True,
        normalize_imagenet=True,
        use_amp=True,
        data=data,
        device=device,
    )

    # 4. S4 — Fusi Multimodal EfficientNet-B0 (concat & gated -> pilih terbaik by val_acc)
    r_s4_concat = train_s4_variant("concat", data=data, device=device)
    r_s4_gated = train_s4_variant("gated", data=data, device=device)
    best_s4 = max([r_s4_concat, r_s4_gated], key=lambda r: (r["best_val_acc"], r["best_val_macro_f1"]))
    print(f"\n[EXPORT] Varian S4 terbaik berdasarkan val_acc: {best_s4['run_name']} (val_acc={best_s4['best_val_acc']:.4f})", flush=True)

    # Ekspor bobot terbaik ke folder models/ (move agar tidak menggandakan file .pt ratusan MB di disk)
    export_map = {
        "s1_best.pt": RUNS_DIR / "s1_preprocess_aug_imbalance" / "best.pt",
        "s2_best.pt": RUNS_DIR / "s2_resnet50_preprocess_aug_imbalance" / "best.pt",
        "s3_best.pt": RUNS_DIR / "efficientnet_b0_preprocess_aug_imbalance" / "best.pt",
        "s4_best.pt": RUNS_DIR / best_s4["run_name"] / "best.pt",
    }
    for dst_name, src_path in export_map.items():
        dst_path = MODELS_DIR / dst_name
        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            size_mb = dst_path.stat().st_size / (1024 * 1024)
            print(f"[EXPORT] {src_path} -> models/{dst_name} ({size_mb:.1f} MB)", flush=True)

    # Simpan metadata inferensi S4 & ringkasan metrik S1–S4 untuk web app
    model_manifest = {
        "image_size": SIZE,
        "classes": data["classes"],
        "s4": {
            "fusion": best_s4["fusion"],
            "run_name": best_s4["run_name"],
            "varieties": data["tab_stats"]["varieties"],
            "age_mean": data["tab_stats"]["age_mean"],
            "age_std": data["tab_stats"]["age_std"],
            "n_meta": len(data["tab_stats"]["varieties"]) + 2,
        },
        "metrics": {
            "S1": r_s1,
            "S2": r_s2,
            "S3": r_s3,
            "S4_concat": r_s4_concat,
            "S4_gated": r_s4_gated,
            "S4_selected": best_s4["run_name"],
        },
    }
    (MODELS_DIR / "model_manifest.json").write_text(json.dumps(model_manifest, indent=2), encoding="utf-8")

    total_min = (time.time() - t_all) / 60.0
    print(f"\n{'=' * 72}", flush=True)
    print(f"[ALL DONE] Total waktu: {total_min:.2f} menit", flush=True)
    print(f"  S1 (CNN Baseline)    : Test Acc={r_s1['test_acc']:.4f} | Macro-F1={r_s1['test_macro_f1']:.4f}", flush=True)
    print(f"  S2 (ResNet-50)       : Test Acc={r_s2['test_acc']:.4f} | Macro-F1={r_s2['test_macro_f1']:.4f}", flush=True)
    print(f"  S3 (EfficientNet-B0) : Test Acc={r_s3['test_acc']:.4f} | Macro-F1={r_s3['test_macro_f1']:.4f}", flush=True)
    print(f"  S4 ({best_s4['fusion']:6s} terbaik) : Test Acc={best_s4['test_acc']:.4f} | Macro-F1={best_s4['test_macro_f1']:.4f}", flush=True)
    print(f"{'=' * 72}", flush=True)


if __name__ == "__main__":
    main()
