---
title: Paddy Doctor
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# 🌾 Paddy Doctor — Klasifikasi Penyakit Daun Padi (Streamlit)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan **10 kelas penyakit daun padi** dari dataset *Paddy Doctor*, dilengkapi visualisasi **Grad-CAM**, kotak informasi agronomis (gejala khas & saran penanganan awal), dukungan mode **Citra** maupun **Citra + metadata** (varietas & umur tanaman), serta perbandingan prediksi lintas 5 skenario model (**S1–S5**).

---

## Fitur Utama

- **2 Mode Prediksi Modular (Sidebar Kiri):**
  - **`Citra`**: inferensi berbasis gambar daun saja; input *Varietas* dan *Umur tanaman* otomatis dinonaktifkan (`disabled`) dan tidak dikirim ke pipeline inferensi. Model Utama aktif: **S3 — EfficientNet-B0**.
  - **`Citra + metadata`**: menggabungkan citra dengan metadata **Varietas** (10 varietas Paddy Doctor) dan **Umur tanaman** (`45–82` hari). Model Utama: **S5 — Ensemble Heterogen** (*soft voting* rata-rata probabilitas empat base model S5: ResNet-50, EfficientNet-B0 concat & gated, Swin-T concat; anggota & bobot di `models/model_manifest.json` kunci `s5`).
- **Visualisasi Grad-CAM:** menampilkan citra asli berdampingan dengan peta fokus (*heatmap* JET) dari layer konvolusi terakhir model CNN aktif.
- **Top-3 Prediksi Model Utama:** menampilkan probabilitas Top-1 paling menonjol diikuti Top-2 & Top-3 sebagai pembanding.
- **Kotak Informasi Penyakit:** deskripsi singkat, gejala khas, dan saran penanganan awal untuk kelas Top-1 (seluruh 10 kelas).
- **Perbandingan Model Lain (Top-1):** grid kartu dinamis untuk membandingkan prediksi Top-1 seluruh skenario terdaftar (**S1–S5**).
- **Mode Hybrid Otomatis (Asli + Fallback Dummy):** aplikasi otomatis memuat bobot asli `.pt` / `.joblib` yang tersedia di folder `models/`, dan fallback aman ke mode *Dummy* deterministik hanya untuk skenario yang bobotnya belum tersedia (tanpa error).

---

## Daftar 10 Kelas Paddy Doctor

1. `bacterial_leaf_blight` — Hawar Daun Bakteri (Kresek)
2. `bacterial_leaf_streak` — Gores Daun Bakteri
3. `bacterial_panicle_blight` — Hawar Malai Bakteri
4. `blast` — Blas Padi
5. `brown_spot` — Bercak Cokelat
6. `dead_heart` — Sundep (Penggerek Batang)
7. `downy_mildew` — Embun Bulu (Bulai Padi)
8. `hispa` — Hama Hispa
9. `normal` — Daun Padi Sehat
10. `tungro` — Penyakit Virus Tungro

---

## Struktur Folder & Keterangan File

```text
Streamlit-PaddyDisease/
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema dasar Streamlit & batas ukuran upload
├── models/
│   ├── README.md                   # Panduan penempatan file bobot model S1–S5 (.pt / .joblib)
│   ├── model_manifest.json         # Metadata preprocessing S4 + konfigurasi soft voting S5 (members & weights)
│   ├── s1_best.pt                  # Bobot PyTorch S1 — CNN + aug + sampler (Git LFS, 221.6 MiB)
│   ├── s2_best.pt                  # Bobot PyTorch S2 — ResNet-50 (Git LFS, 90.0 MiB)
│   ├── s3_best.pt                  # Bobot PyTorch S3 — EfficientNet-B0 (Git LFS, 15.6 MiB)
│   ├── s4_swint_concat.pt          # Bobot PyTorch S4 — Swin-T + Fusi Multimodal Concat, 224 px (Git LFS, 106 MiB)
│   ├── s5_*.pt                     # Empat base model S5 (resnet50_image, effb0_concat, effb0_gated, swint_concat; Git LFS)
├── notebooks/
│   ├── README.md                   # Keterangan notebook referensi eksperimen
│   ├── baseline.ipynb              # Eksperimen baseline CNN mentah
│   ├── S1_baseline_preprocess_aug.ipynb  # Eksperimen S1 (CNN + Preprocess + Aug + Sampler)
│   ├── S2_ResNet.ipynb             # Eksperimen S2 (Transfer Learning ResNet-50)
│   ├── S3_EfficientNet.ipynb       # Eksperimen S3 (Transfer Learning EfficientNet-B0)
│   ├── S4b_fusi_effnet_resep_S3.ipynb    # Eksperimen S4 (Fusi Multimodal Concat & Gated)
│   └── Colab_Train_Export_S2_to_S4.ipynb # Notebook Google Colab GPU L4 untuk training & ekspor S2–S4
├── src/
│   ├── __init__.py                 # Inisialisasi paket Python src
│   ├── config.py                   # 10 kelas standar, 10 varietas, ukuran input (256x256), & flag USE_DUMMY_MODEL
│   ├── architectures.py            # Definisi arsitektur PyTorch S1–S4 (identik dengan notebook training)
│   ├── disease_info.py             # Basis pengetahuan agronomis, gejala khas, & penanganan awal 10 kelas
│   ├── model_registry.py           # Registry modular S1–S5, loader cached (@st.cache_resource), & auto-detect bobot
│   ├── inference.py                # Pipeline preprocessing citra/metadata & inferensi Top-3 / Top-1
│   └── gradcam_utils.py            # Generator Grad-CAM asli (PyTorch hook) & fallback heatmap sintetis
├── app.py                          # Entry point utama web app Streamlit (UI + Custom CSS)
├── Dockerfile                      # Image Docker ringan (PyTorch CPU + Streamlit port 7860) untuk Hugging Face Spaces
├── .dockerignore                   # Pengecualian file non-runtime saat build Docker
├── .gitattributes                  # Aturan Git LFS untuk bobot model (*.pt, *.pth, *.joblib)
├── train_s1_to_s4.py               # Script runner training lokal GPU (CUDA) untuk S1–S4
├── requirements.txt                # Daftar dependensi Python
├── .gitignore                      # Pengecualian .venv, dataset mentah, dan artefak training lokal
└── README.md                       # Dokumentasi utama proyek & konfigurasi YAML Hugging Face Spaces
```

---

## Cara Instalasi & Menjalankan Aplikasi

### 1. Clone Repository
```bash
git clone <url-repository-anda>
cd Streamlit-PaddyDisease
```

### 2. Buat Virtual Environment & Instal Dependensi

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Catatan GPU (Opsional):** Untuk inferensi di web app, `torch` CPU sudah sangat cepat (~35–133 ms/gambar). Jika ingin melatih model secara lokal dengan GPU NVIDIA CUDA, instal PyTorch sesuai versi CUDA Anda dari [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Bobot Model untuk Deploy (`models/`)
- Seluruh file bobot (`s1_best.pt`, `s2_best.pt`, `s3_best.pt`, `s4_swint_concat.pt`, `s5_*.pt`) dikelola otomatis melalui **Git LFS** (`.gitattributes`), sehingga semuanya siap langsung di-deploy bersama `models/model_manifest.json` tanpa kena batas ukuran file 100 MB.
- Jika suatu bobot belum ada di `models/`, aplikasi tetap berjalan lancar tanpa error (otomatis fallback ke mode *Dummy* hanya untuk skenario tersebut).
- Untuk melatih ulang & mengekspor bobot S2–S4 di Google Colab (GPU L4), jalankan [notebooks/Colab_Train_Export_S2_to_S4.ipynb](notebooks/Colab_Train_Export_S2_to_S4.ipynb).

---

## Cara Deploy ke Hugging Face Spaces (Gratis — 16 GB RAM CPU)

Repository ini sudah dilengkapi `Dockerfile`, `.dockerignore`, `.gitattributes` (Git LFS), dan YAML header Hugging Face Spaces di bagian atas `README.md`.

1. Buat akun/login di [huggingface.co](https://huggingface.co) → klik **+ New Space**.
2. Isi nama Space (mis. `paddy-doctor`), pilih **SDK: Docker** (Blank), hardware **CPU basic (16 GB RAM — Free)** → klik **Create Space**.
3. Buat Access Token bertipe **Write** di [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
4. Push folder proyek ini dari PowerShell (gunakan token sebagai password saat diminta):
   ```powershell
   cd "c:\ntar dipindah\KULIAH\damin\fp\Streamlit-PaddyDisease"
   git init
   git lfs install
   git add .
   git commit -m "Deploy Paddy Doctor (S1-S4 real weights + Grad-CAM)"
   git branch -M main
   git remote add space https://huggingface.co/spaces/<USERNAME-HF>/<NAMA-SPACE>
   git push -u space main
   ```
5. Tunggu build Docker selesai (~2–3 menit). Aplikasi langsung online di `https://huggingface.co/spaces/<USERNAME-HF>/<NAMA-SPACE>` dan bisa diakses dari HP maupun laptop mana saja!

### 4. Jalankan Aplikasi Streamlit

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

**macOS / Linux (dengan venv aktif):**
```bash
streamlit run app.py
```

Buka di browser: `http://localhost:8501`

---

## Opsi Akses dari HP / Jaringan Lain

- **Satu Wi-Fi (LAN):**
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py --server.address 0.0.0.0 --server.port 8501
  ```
  Lalu akses `http://<IP-lokal-laptop>:8501` dari browser HP.
- **Remote beda jaringan (Cloudflare Quick Tunnel):**
  ```powershell
  cloudflared tunnel --url http://127.0.0.1:8501 --no-autoupdate
  ```
  Buka tautan `https://....trycloudflare.com` yang muncul di terminal.

---

## Skenario Model Terdaftar (`src/model_registry.py`)

| Kode | Nama Model | File Bobot | Butuh Metadata | Peran di Web App |
| :---: | :--- | :--- | :---: | :--- |
| **S1** | CNN + aug + sampler | `models/s1_best.pt` | Tidak | Model Pembanding (Citra) |
| **S2** | ResNet-50 | `models/s2_best.pt` | Tidak | Model Pembanding (Citra) |
| **S3** | EfficientNet-B0 | `models/s3_best.pt` | Tidak | Model Utama mode `Citra` & sumber Grad-CAM |
| **S4** | Fusi Multimodal Swin-T (concat) | `models/s4_swint_concat.pt` | Ya | Model Utama mode `Citra + metadata` (selama S5 belum ada) |
| **S5** | Ensemble Heterogen | `models/s5_*.pt` (soft voting 4 base model, `model_manifest.json` → `s5`) | Ya | Model Utama mode `Citra + metadata` |
