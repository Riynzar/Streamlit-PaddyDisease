# 🌾 Paddy Doctor — Klasifikasi Penyakit Daun Padi (Streamlit)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan **10 kelas penyakit daun padi** dari dataset *Paddy Doctor*, dilengkapi visualisasi **Grad-CAM**, kotak informasi agronomis (gejala khas & saran penanganan awal), dukungan mode **Citra** maupun **Citra + metadata** (varietas & umur tanaman), serta perbandingan prediksi lintas 5 skenario model (**S1–S5**).

---

## Fitur Utama

- **2 Mode Prediksi Modular (Sidebar Kiri):**
  - **`Citra`**: inferensi berbasis gambar daun saja; input *Varietas* dan *Umur tanaman* otomatis dinonaktifkan (`disabled`) dan tidak dikirim ke pipeline inferensi. Model Utama aktif: **S3 — EfficientNet-B0**.
  - **`Citra + metadata`**: menggabungkan citra dengan metadata **Varietas** (10 varietas Paddy Doctor) dan **Umur tanaman** (`45–82` hari). Model Utama otomatis memakai **S4 — Fusi Multimodal** selama bobot **S5 — Ensemble Heterogen** (`s5_meta.joblib`) belum tersedia.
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
│   ├── model_manifest.json         # Metadata preprocessing S4 (varieties, age_mean/std, fusion=gated)
│   ├── s1_best.pt                  # [Gitignored: 221.6 MiB > batas 100 MB GitHub; pakai Git LFS jika ingin push]
│   ├── s2_best.pt                  # Bobot PyTorch S2 — ResNet-50 (90.0 MiB, siap deploy)
│   ├── s3_best.pt                  # Bobot PyTorch S3 — EfficientNet-B0 (15.6 MiB, siap deploy)
│   ├── s4_best.pt                  # Bobot PyTorch S4 — Fusi Multimodal Gated (22.5 MiB, siap deploy)
│   └── s5_meta.joblib              # [Menyusul] Bobot Meta-Learner S5 — Ensemble Heterogen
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
├── train_s1_to_s4.py               # Script runner training lokal GPU (CUDA) untuk S1–S4
├── requirements.txt                # Daftar dependensi Python
├── .gitignore                      # Pengecualian .venv, bobot .pt/.joblib, dataset, dan artefak training
└── README.md                       # Dokumentasi utama proyek ini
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
- File penting untuk deploy (`app.py`, `src/`, `.streamlit/config.toml`, `requirements.txt`, `models/model_manifest.json`, `models/s2_best.pt`, `models/s3_best.pt`, `models/s4_best.pt`, serta nanti `models/s5_meta.joblib`) **tidak di-ignore** sehingga siap langsung ikut ter-deploy (mis. di Streamlit Community Cloud / Hugging Face Spaces).
- Hanya `models/s1_best.pt` (**221,6 MiB**) yang di-ignore secara default karena melebihi batas keras GitHub **100 MB** per file tanpa Git LFS. Jika ingin menyertakan `s1_best.pt` juga ke GitHub/Hugging Face Spaces, aktifkan Git LFS (`git lfs install` → `git lfs track "models/*.pt"`) lalu hapus baris `models/s1_best.pt` di `.gitignore`.
- Jika suatu bobot belum ada di `models/`, aplikasi tetap berjalan lancar tanpa error (otomatis fallback ke mode *Dummy* hanya untuk skenario tersebut).
- Untuk melatih ulang & mengekspor bobot S2–S4 di Google Colab (GPU L4), jalankan [notebooks/Colab_Train_Export_S2_to_S4.ipynb](notebooks/Colab_Train_Export_S2_to_S4.ipynb).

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
| **S1** | CNN Baseline | `models/s1_best.pt` | Tidak | Model Pembanding (Citra) |
| **S2** | ResNet-50 | `models/s2_best.pt` | Tidak | Model Pembanding (Citra) |
| **S3** | EfficientNet-B0 | `models/s3_best.pt` | Tidak | Model Utama mode `Citra` & sumber Grad-CAM |
| **S4** | Fusi Multimodal | `models/s4_best.pt` | Ya | Model Utama mode `Citra + metadata` (selama S5 belum ada) |
| **S5** | Ensemble Heterogen | `models/s5_meta.joblib` | Ya | Model Utama akhir mode `Citra + metadata` (menyusul) |
