# Direktori Bobot Model (`models/`)

Letakkan file bobot model hasil pelatihan untuk skenario **S1–S5** di direktori ini agar dapat dimuat oleh `src/model_registry.py`.

## Daftar File Bobot yang Diharapkan

| Skenario | Nama Model | File Bobot | Format | Membutuhkan Metadata |
| :--- | :--- | :--- | :--- | :---: |
| **S1** | CNN Baseline | `s1_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S2** | ResNet | `s2_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S3** | EfficientNet-B0 *(Model Utama Citra & Grad-CAM)* | `s3_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S4** | Fusi Multimodal | `s4_best.pt` | PyTorch (`state_dict` / checkpoint) | Ya |
| **S5** | Ensemble Heterogen *(Model Utama Citra + Metadata)* | `s5_meta.joblib` | Scikit-Learn / Joblib meta-learner | Ya |

## Cara Beralih dari Mode Dummy ke Model Asli

1. Salin file bobot `.pt` dan `.joblib` ke dalam folder `models/` sesuai nama di tabel di atas.
2. Lengkapi implementasi pemuatan arsitektur & inferensi pada komentar `# TODO: PLUG REAL MODEL HERE` di:
   - `src/model_registry.py`
   - `src/inference.py`
   - `src/gradcam_utils.py`
3. Ubah flag `USE_DUMMY_MODEL = False` di `src/config.py` (atau set environment variable `PADDY_USE_DUMMY_MODEL=false`).
4. Jalankan ulang aplikasi dengan `streamlit run app.py`.
