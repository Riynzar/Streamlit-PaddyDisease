# Direktori Bobot Model (`models/`)

Letakkan file bobot model hasil pelatihan untuk skenario **S1–S5** di direktori ini agar dapat dimuat oleh `src/model_registry.py`.

## Daftar File Bobot yang Diharapkan

| Skenario | Nama Model | File Bobot | Format | Membutuhkan Metadata |
| :--- | :--- | :--- | :--- | :---: |
| **S1** | CNN + aug + sampler | `s1_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S2** | ResNet | `s2_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S3** | EfficientNet-B0 *(Model Utama Citra & Grad-CAM)* | `s3_best.pt` | PyTorch (`state_dict` / checkpoint) | Tidak |
| **S4** | Fusi Multimodal Swin-T (concat, 224 px) | `s4_swint_concat.pt` | PyTorch (`state_dict`, dari `S4d_swin_30epoch`) | Ya |
| **S5** | Ensemble Heterogen *(Model Utama Citra + Metadata)* | — (tanpa file bobot) | Soft voting S1–S4 | Ya |

### Konfigurasi S5 (Soft Voting)

S5 tidak membutuhkan file bobot sendiri: probabilitas softmax anggota (default S1–S4) dirata-rata berbobot.
Atur anggota & bobot di `model_manifest.json` kunci `s5` (bobot dinormalisasi otomatis; hanya anggota berbobot asli yang ikut voting):

```json
"s5": {"method": "soft_voting", "members": ["S1", "S2", "S3", "S4"],
       "weights": {"S1": 1.0, "S2": 1.0, "S3": 1.0, "S4": 1.0}}
```

## Cara Beralih dari Mode Dummy ke Model Asli

1. Salin file bobot `.pt` dan `.joblib` ke dalam folder `models/` sesuai nama di tabel di atas.
2. Lengkapi implementasi pemuatan arsitektur & inferensi pada komentar `# TODO: PLUG REAL MODEL HERE` di:
   - `src/model_registry.py`
   - `src/inference.py`
   - `src/gradcam_utils.py`
3. Ubah flag `USE_DUMMY_MODEL = False` di `src/config.py` (atau set environment variable `PADDY_USE_DUMMY_MODEL=false`).
4. Jalankan ulang aplikasi dengan `streamlit run app.py`.
