"""Entry point utama aplikasi web Paddy Doctor (Streamlit)."""

from __future__ import annotations

import html
import io
from typing import Any, Dict, Optional

import streamlit as st
from PIL import Image, ImageOps

from src.config import (
    AGE_DEFAULT,
    AGE_MAX,
    AGE_MIN,
    CLASS_NAMES,
    MODE_IMAGE_METADATA,
    MODE_IMAGE_ONLY,
    PREDICTION_MODES,
    USE_DUMMY_MODEL,
    VARIETIES,
)
from src.disease_info import get_disease_info
from src.gradcam_utils import generate_gradcam
from src.inference import InferenceBundle, ModelPredictionResult, run_inference_pipeline
from src.model_registry import (
    GRADCAM_MODEL_KEY,
    MODEL_REGISTRY,
    get_preferred_gradcam_model_key,
    get_primary_model_key,
    has_real_weight,
)

st.set_page_config(
    page_title="Paddy Doctor — Klasifikasi Penyakit Daun Padi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Menyuntikkan tema visual & styling kustom sesuai spesifikasi Paddy Doctor."""
    st.markdown(
        """
<style>
/* ===== Global & Main Canvas ===== */
.stApp {
    background-color: #f4f6f0;
    color: #1c2b0e;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}

/* Header bar Streamlit agar menyatu dengan latar utama */
header[data-testid="stHeader"] {
    background-color: rgba(244, 246, 240, 0.9);
}

/* ===== Sidebar Kiri (#263814) ===== */
section[data-testid="stSidebar"] {
    background-color: #263814;
    border-right: 1px solid #1c2b0e;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.5rem;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #ffffff !important;
}

.sidebar-brand {
    margin-bottom: 1.2rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.14);
}

.sidebar-brand-title {
    color: #c6e86c !important;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin: 0 0 0.25rem 0;
}

.sidebar-brand-subtitle {
    color: #e2ebd8 !important;
    font-size: 0.92rem;
    font-weight: 400;
    margin: 0;
}

.sidebar-section-label {
    color: #c6e86c !important;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 1.15rem 0 0.35rem 0;
}

/* File Uploader di Sidebar */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: rgba(255, 255, 255, 0.07);
    border: 1.5px dashed rgba(198, 232, 108, 0.55);
    border-radius: 12px;
    padding: 0.85rem;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background-color: #ffffff !important;
    color: #1c2b0e !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small {
    color: #e9f2df !important;
}

/* Selectbox di Sidebar: teks tetap jelas & terbaca */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #1c2b0e !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] input {
    color: #1c2b0e !important;
    -webkit-text-fill-color: #1c2b0e !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"][aria-disabled="true"] > div,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[aria-disabled="true"] {
    background-color: rgba(255, 255, 255, 0.14) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
    opacity: 0.65;
}

section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[aria-disabled="true"] span {
    color: #d7e2cc !important;
    -webkit-text-fill-color: #d7e2cc !important;
}

/* Slider di Sidebar */
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
section[data-testid="stSidebar"] [data-testid="stThumbValue"] {
    color: #ffffff !important;
}

/* Tombol Prediksi di Sidebar */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background-color: #c6e86c !important;
    color: #1c2b0e !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 1rem !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.01em;
    transition: background-color 0.18s ease, transform 0.12s ease;
    margin-top: 0.5rem;
}

section[data-testid="stSidebar"] .stButton > button p {
    color: #1c2b0e !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {
    background-color: #b5db56 !important;
    color: #1c2b0e !important;
}

section[data-testid="stSidebar"] .stButton > button:disabled {
    background-color: rgba(198, 232, 108, 0.35) !important;
    color: rgba(28, 43, 14, 0.65) !important;
    cursor: not-allowed;
}

.sidebar-hint {
    color: #d3e0c5;
    font-size: 0.8rem;
    line-height: 1.45;
    margin-top: 0.5rem;
    background: rgba(255, 255, 255, 0.06);
    padding: 0.65rem 0.75rem;
    border-radius: 10px;
}

/* ===== Kartu Putih Utama ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #dce3d5 !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.45rem;
    box-shadow: 0 2px 8px rgba(28, 43, 14, 0.03);
}

.pd-card {
    background-color: #ffffff;
    border: 1px solid #dce3d5;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 2px 8px rgba(28, 43, 14, 0.03);
}

.pd-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #1c2b0e;
    margin: 0 0 0.6rem 0;
}

.pd-section-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 1rem;
}

.pd-section-title {
    font-size: 1.18rem;
    font-weight: 800;
    color: #1c2b0e;
    margin: 0;
}

.pd-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}

.pd-badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}

.pd-badge-mode {
    background-color: #eaf2df;
    color: #263814;
    border: 1px solid #cfe0b8;
}

.pd-badge-dummy {
    background-color: #fff6d8;
    color: #6b4e00;
    border: 1px solid #ebd794;
}

/* ===== Bar Probabilitas Top-3 Model Utama ===== */
.pd-top1-box {
    background-color: #f7faf2;
    border: 1.5px solid #263814;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
}

.pd-top1-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.45rem;
}

.pd-top1-label {
    font-size: 1.25rem;
    font-weight: 800;
    color: #1c2b0e;
}

.pd-top1-rank {
    display: inline-block;
    background-color: #263814;
    color: #c6e86c;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    margin-right: 0.5rem;
    vertical-align: middle;
}

.pd-top1-pct {
    font-size: 1.35rem;
    font-weight: 800;
    color: #263814;
}

.pd-bar-track {
    width: 100%;
    height: 12px;
    background-color: #e6ece0;
    border-radius: 999px;
    overflow: hidden;
}

.pd-bar-track-sm {
    height: 9px;
}

.pd-bar-fill-top1 {
    height: 100%;
    background-color: #263814;
    border-radius: 999px;
}

.pd-bar-fill-alt {
    height: 100%;
    background-color: #7cb342;
    border-radius: 999px;
}

.pd-alt-item {
    padding: 0.65rem 0.85rem;
    border: 1px solid #e7ede1;
    border-radius: 10px;
    background-color: #fcfdf9;
    margin-bottom: 0.55rem;
}

.pd-alt-item:last-child {
    margin-bottom: 0;
}

.pd-alt-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
}

.pd-alt-label {
    font-size: 0.96rem;
    font-weight: 600;
    color: #2c3d1e;
}

.pd-alt-pct {
    font-size: 0.95rem;
    font-weight: 700;
    color: #4f7a24;
}

/* ===== Kotak Informasi Penyakit (#c6e86c) ===== */
.pd-disease-box {
    background-color: #c6e86c;
    color: #1c2b0e;
    border-radius: 14px;
    padding: 1.35rem 1.55rem;
    margin-bottom: 1.25rem;
    border: 1px solid #b5db56;
}

.pd-disease-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}

.pd-disease-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #1c2b0e;
    margin: 0;
}

.pd-disease-category {
    background-color: rgba(38, 56, 20, 0.14);
    color: #1c2b0e;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
}

.pd-disease-desc {
    font-size: 0.96rem;
    line-height: 1.6;
    color: #1c2b0e;
    margin: 0 0 1rem 0;
}

.pd-disease-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 1rem;
}

.pd-disease-subcard {
    background-color: rgba(255, 255, 255, 0.45);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
}

.pd-disease-subcard h4 {
    margin: 0 0 0.45rem 0;
    font-size: 0.92rem;
    font-weight: 800;
    color: #1c2b0e;
}

.pd-disease-subcard ul {
    margin: 0;
    padding-left: 1.15rem;
    font-size: 0.89rem;
    line-height: 1.55;
    color: #1c2b0e;
}

.pd-disease-subcard li {
    margin-bottom: 0.3rem;
}

/* ===== Grid Kartu Model Pembanding (Top-1) ===== */
.pd-comp-heading {
    font-size: 1.12rem;
    font-weight: 800;
    color: #1c2b0e;
    margin: 0.25rem 0 0.85rem 0;
}

.pd-comp-card {
    background-color: #ffffff;
    border: 1px solid #dce3d5;
    border-radius: 14px;
    padding: 1rem 1.05rem;
    height: 100%;
    min-height: 148px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 2px 6px rgba(28, 43, 14, 0.03);
}

.pd-comp-card-disabled {
    background-color: #f8faf5;
    border: 1px dashed #cdd7c3;
}

.pd-comp-model-key {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #5b7049;
    margin-bottom: 0.12rem;
}

.pd-comp-model-name {
    font-size: 0.96rem;
    font-weight: 800;
    color: #1c2b0e;
    margin-bottom: 0.65rem;
}

.pd-comp-pred-name {
    font-size: 0.98rem;
    font-weight: 700;
    color: #263814;
    margin-bottom: 0.25rem;
}

.pd-comp-pred-pct {
    font-size: 1.15rem;
    font-weight: 800;
    color: #1c2b0e;
    margin-bottom: 0.45rem;
}

.pd-comp-unavailable {
    font-size: 0.84rem;
    font-weight: 600;
    color: #66755a;
    background-color: #edf2e6;
    padding: 0.5rem 0.65rem;
    border-radius: 8px;
    line-height: 1.4;
}

/* ===== Empty State & Preview ===== */
.pd-empty-hero {
    background-color: #ffffff;
    border: 1px solid #dce3d5;
    border-radius: 14px;
    padding: 2rem 2rem 1.75rem 2rem;
    margin-bottom: 1.1rem;
}

.pd-empty-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: #1c2b0e;
    margin: 0 0 0.45rem 0;
}

.pd-empty-lead {
    font-size: 0.98rem;
    color: #465738;
    line-height: 1.6;
    margin: 0 0 1.25rem 0;
}

.pd-step-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.85rem;
}

.pd-step-card {
    background-color: #f7faf2;
    border: 1px solid #dce3d5;
    border-radius: 12px;
    padding: 0.95rem 1rem;
}

.pd-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 999px;
    background-color: #263814;
    color: #c6e86c;
    font-weight: 800;
    font-size: 0.82rem;
    margin-bottom: 0.5rem;
}

.pd-step-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #1c2b0e;
    margin: 0 0 0.25rem 0;
}

.pd-step-desc {
    font-size: 0.85rem;
    color: #4c5e3d;
    line-height: 1.45;
    margin: 0;
}

.pd-caption {
    font-size: 0.84rem;
    color: #4c5e3d;
    margin-top: 0.4rem;
}

.pd-img-card-label {
    font-size: 0.98rem;
    font-weight: 800;
    color: #1c2b0e;
    margin: 0 0 0.5rem 0;
}

.pd-meta-pill {
    display: inline-block;
    background-color: #eef4e4;
    color: #263814;
    border: 1px solid #d5e2c3;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 0.4rem;
    margin-bottom: 0.35rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_html(markup: str) -> None:
    """Merender HTML via st.markdown tanpa baris kosong/indentasi agar tidak terbaca sebagai code block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def load_uploaded_image(uploaded_file: Any) -> Image.Image:
    """Membaca file unggahan menjadi objek PIL RGB dengan koreksi orientasi EXIF."""
    raw_bytes = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(raw_bytes))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def render_sidebar() -> Dict[str, Any]:
    """Merender sidebar kiri sesuai urutan komponen pada spesifikasi."""
    with st.sidebar:
        # 1. Header Sidebar
        st.markdown(
            """
<div class="sidebar-brand">
    <p class="sidebar-brand-title">Paddy Doctor</p>
    <p class="sidebar-brand-subtitle">Klasifikasi penyakit daun padi</p>
</div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Input Citra (Wajib)
        st.markdown('<p class="sidebar-section-label">1. Input Citra (Wajib)</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah foto daun padi",
            type=["jpg", "jpeg", "png"],
            help="Format yang didukung: JPG, JPEG, atau PNG.",
        )

        # 3. Input Metadata (Opsional & Modular)
        st.markdown('<p class="sidebar-section-label">2. Mode & Metadata</p>', unsafe_allow_html=True)
        mode = st.radio(
            "Mode Prediksi",
            options=PREDICTION_MODES,
            index=0,
            help=(
                "Pilih 'Citra' untuk inferensi berbasis gambar saja (Model Utama sementara: S2 — ResNet-50), "
                "atau 'Citra + metadata' untuk menyertakan varietas dan umur tanaman "
                "(Model Utama: S4 — Fusi Multimodal / S5 — Ensemble Heterogen)."
            ),
        )

        metadata_disabled = mode == MODE_IMAGE_ONLY
        variety = st.selectbox(
            "Varietas",
            options=VARIETIES,
            index=0,
            disabled=metadata_disabled,
        )
        age = st.slider(
            "Umur tanaman (hari)",
            min_value=AGE_MIN,
            max_value=AGE_MAX,
            value=AGE_DEFAULT,
            disabled=metadata_disabled,
        )

        # 4. Tombol Aksi
        predict_clicked = st.button(
            "Prediksi",
            width="stretch",
            disabled=uploaded_file is None,
        )

        if uploaded_file is None:
            st.markdown(
                '<div class="sidebar-hint">Unggah citra daun padi terlebih dahulu untuk mengaktifkan tombol <strong>Prediksi</strong>.</div>',
                unsafe_allow_html=True,
            )
        elif metadata_disabled:
            st.markdown(
                '<div class="sidebar-hint">Mode <strong>Citra</strong> aktif: input varietas &amp; umur dinonaktifkan dan tidak dikirim ke pipeline inferensi.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="sidebar-hint">Mode <strong>Citra + metadata</strong> aktif: varietas <strong>{html.escape(variety)}</strong>, umur <strong>{age} hari</strong>.</div>',
                unsafe_allow_html=True,
            )

    metadata = None if metadata_disabled else {"variety": variety, "age": int(age)}

    return {
        "uploaded_file": uploaded_file,
        "mode": mode,
        "metadata": metadata,
        "predict_clicked": predict_clicked,
    }


def render_empty_state(mode: str) -> None:
    """Menampilkan panduan singkat saat belum ada citra yang diunggah."""
    primary_key = get_primary_model_key(mode)
    primary_spec = MODEL_REGISTRY[primary_key]

    real_keys = [k for k in MODEL_REGISTRY if (not USE_DUMMY_MODEL) and has_real_weight(k)]
    if real_keys:
        status_badge = (
            f'<span class="pd-badge pd-badge-mode">'
            f'Model Asli Aktif ({len(real_keys)}/{len(MODEL_REGISTRY)}: {", ".join(real_keys)})'
            f'</span>'
        )
    else:
        status_badge = '<span class="pd-badge pd-badge-dummy">Mode Placeholder (Dummy Model Aktif)</span>'

    _render_html(
        f"""
<div class="pd-empty-hero">
    <div class="pd-section-header">
        <p class="pd-empty-title">Selamat datang di Paddy Doctor</p>
        <div class="pd-badges">
            <span class="pd-badge pd-badge-mode">Model Utama: {html.escape(primary_spec.display_name)}</span>
            {status_badge}
        </div>
    </div>
    <p class="pd-empty-lead">
        Aplikasi klasifikasi <strong>10 kelas penyakit daun padi</strong> lengkap dengan visualisasi
        <strong>Grad-CAM</strong>, ringkasan gejala &amp; saran penanganan awal, serta perbandingan prediksi
        lintas skenario model (<strong>S1–S5</strong>).
    </p>
    <div class="pd-step-grid">
        <div class="pd-step-card">
            <div class="pd-step-num">1</div>
            <p class="pd-step-title">Unggah Citra Daun</p>
            <p class="pd-step-desc">Pilih foto daun padi berformat JPG, JPEG, atau PNG melalui panel sidebar di sebelah kiri.</p>
        </div>
        <div class="pd-step-card">
            <div class="pd-step-num">2</div>
            <p class="pd-step-title">Pilih Mode Prediksi</p>
            <p class="pd-step-desc">Gunakan mode <strong>Citra</strong> saja atau aktifkan <strong>Citra + metadata</strong> (varietas &amp; umur tanaman).</p>
        </div>
        <div class="pd-step-card">
            <div class="pd-step-num">3</div>
            <p class="pd-step-title">Klik Tombol Prediksi</p>
            <p class="pd-step-desc">Lihat peta fokus Grad-CAM, hasil Top-3 Model Utama, info penyakit, dan perbandingan model lainnya.</p>
        </div>
    </div>
</div>
        """
    )

    # Ringkasan singkat 5 skenario yang terdaftar
    scenario_pills = "".join(
        f'<span class="pd-meta-pill"><strong>{html.escape(spec.key)}</strong> · {html.escape(spec.name)} '
        f'({"Asli" if ((not USE_DUMMY_MODEL) and has_real_weight(spec.key)) else "Dummy"})</span>'
        for spec in MODEL_REGISTRY.values()
    )
    _render_html(
        f"""
<div class="pd-card">
    <p class="pd-card-title">Skenario Model Terdaftar (S1–S5)</p>
    <div>{scenario_pills}</div>
</div>
        """
    )


def render_preview_state(
    image: Image.Image,
    filename: str,
    mode: str,
    metadata: Optional[Dict[str, Any]],
) -> None:
    """Menampilkan preview citra input sebelum tombol Prediksi diklik."""
    primary_spec = MODEL_REGISTRY[get_primary_model_key(mode)]
    meta_pills = [
        f'<span class="pd-meta-pill">Mode: {html.escape(mode)}</span>',
        f'<span class="pd-meta-pill">Model Utama: {html.escape(primary_spec.display_name)}</span>',
        f'<span class="pd-meta-pill">Ukuran: {image.width} × {image.height} px</span>',
    ]
    if metadata is not None:
        meta_pills.append(
            f'<span class="pd-meta-pill">Varietas: {html.escape(str(metadata["variety"]))}</span>'
        )
        meta_pills.append(
            f'<span class="pd-meta-pill">Umur: {int(metadata["age"])} hari</span>'
        )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown('<p class="pd-img-card-label">Preview Citra Input</p>', unsafe_allow_html=True)
            st.image(image, width="stretch")
            st.markdown(
                f'<p class="pd-caption">File: <strong>{html.escape(filename)}</strong></p>',
                unsafe_allow_html=True,
            )

    with col_right:
        _render_html(
            f"""
<div class="pd-card">
    <p class="pd-card-title">Citra siap dianalisis</p>
    <p style="font-size:0.95rem; color:#465738; line-height:1.6; margin-bottom:0.9rem;">
        Konfigurasi inferensi saat ini sudah siap. Klik tombol <strong>Prediksi</strong> pada sidebar kiri
        untuk menjalankan analisis penyakit daun padi dan menghasilkan visualisasi Grad-CAM.
    </p>
    <div>{"".join(meta_pills)}</div>
</div>
            """
        )


def render_image_and_gradcam_row(
    input_image: Image.Image,
    gradcam_image: Image.Image,
) -> None:
    """Baris 1 — Visualisasi Citra (2 kolom sejajar: Citra input & Grad-CAM)."""
    col_img, col_cam = st.columns(2, gap="medium")

    with col_img:
        with st.container(border=True):
            st.markdown('<p class="pd-img-card-label">Citra input</p>', unsafe_allow_html=True)
            st.image(input_image, width="stretch")
            st.markdown(
                f'<p class="pd-caption">Resolusi citra: {input_image.width} × {input_image.height} px</p>',
                unsafe_allow_html=True,
            )

    with col_cam:
        with st.container(border=True):
            st.markdown('<p class="pd-img-card-label">Grad-CAM</p>', unsafe_allow_html=True)
            st.image(gradcam_image, width="stretch")
            st.markdown(
                '<p class="pd-caption">Grad-CAM: area yang paling mempengaruhi prediksi</p>',
                unsafe_allow_html=True,
            )


def render_primary_model_row(bundle: InferenceBundle) -> None:
    """Baris 2 — Model Utama (Tampil Besar — Top-3 Kelas)."""
    primary = bundle.primary
    top_preds = primary.top_predictions
    top1 = top_preds[0]
    alternatives = top_preds[1:3]

    badges = [f'<span class="pd-badge pd-badge-mode">Mode: {html.escape(bundle.mode)}</span>']
    if bundle.metadata_used is not None:
        v = html.escape(str(bundle.metadata_used["variety"]))
        a = int(bundle.metadata_used["age"])
        badges.append(f'<span class="pd-badge pd-badge-mode">{v} · {a} hari</span>')
    badges.append(
        '<span class="pd-badge pd-badge-dummy">Mode Dummy (bobot belum ada)</span>'
        if bundle.is_dummy
        else '<span class="pd-badge pd-badge-mode">Model Asli</span>'
    )
    badges_html = "".join(badges)

    top1_pct = top1.probability * 100.0
    alt_html_parts = []
    for rank, pred in enumerate(alternatives, start=2):
        pct = pred.probability * 100.0
        alt_html_parts.append(
            f"""
<div class="pd-alt-item">
    <div class="pd-alt-row">
        <span class="pd-alt-label">#{rank} &nbsp;{html.escape(pred.display_name)}</span>
        <span class="pd-alt-pct">{pct:.1f}%</span>
    </div>
    <div class="pd-bar-track pd-bar-track-sm">
        <div class="pd-bar-fill-alt" style="width: {min(100.0, max(0.0, pct)):.2f}%;"></div>
    </div>
</div>
            """.strip()
        )

    _render_html(
        f"""
<div class="pd-card" style="margin-top: 1rem;">
    <div class="pd-section-header">
        <div>
            <div style="font-size:0.78rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#5b7049; margin-bottom:0.15rem;">
                Model Utama — Top-3 Prediksi
            </div>
            <p class="pd-section-title">{html.escape(primary.spec.display_name)}</p>
        </div>
        <div class="pd-badges">{badges_html}</div>
    </div>
    <div class="pd-top1-box">
        <div class="pd-top1-row">
            <span class="pd-top1-label">
                <span class="pd-top1-rank">TOP-1</span>{html.escape(top1.display_name)}
            </span>
            <span class="pd-top1-pct">{top1_pct:.1f}%</span>
        </div>
        <div class="pd-bar-track">
            <div class="pd-bar-fill-top1" style="width: {min(100.0, max(0.0, top1_pct)):.2f}%;"></div>
        </div>
    </div>
    {"".join(alt_html_parts)}
</div>
        """
    )


def render_disease_info_row(top1_class_name: str) -> None:
    """Baris 3 — Kotak Informasi Penyakit berwarna hijau limau (#c6e86c)."""
    info = get_disease_info(top1_class_name)
    symptoms_li = "".join(f"<li>{html.escape(item)}</li>" for item in info["symptoms"])
    treatment_li = "".join(f"<li>{html.escape(item)}</li>" for item in info["treatment"])

    title_text = info["name"]
    local_name = info.get("local_name", "")
    subtitle = (
        f' <span style="font-weight:600; opacity:0.82;">({html.escape(local_name)})</span>'
        if local_name and local_name.lower() != title_text.lower()
        else ""
    )

    _render_html(
        f"""
<div class="pd-disease-box">
    <div class="pd-disease-header">
        <p class="pd-disease-title">Tentang {html.escape(title_text)}{subtitle}</p>
        <span class="pd-disease-category">{html.escape(info["category"])}</span>
    </div>
    <p class="pd-disease-desc">{html.escape(info["description"])}</p>
    <div class="pd-disease-grid">
        <div class="pd-disease-subcard">
            <h4>Gejala Khas</h4>
            <ul>{symptoms_li}</ul>
        </div>
        <div class="pd-disease-subcard">
            <h4>Saran Penanganan Awal</h4>
            <ul>{treatment_li}</ul>
        </div>
    </div>
</div>
        """
    )


def render_comparison_models_row(comparisons: list[ModelPredictionResult]) -> None:
    """Baris 4 — Model Pembanding (Grid Kartu Dinamis — Top-1 Masing-Masing)."""
    st.markdown(
        '<p class="pd-comp-heading">Perbandingan Model Lain (Top-1)</p>',
        unsafe_allow_html=True,
    )

    if not comparisons:
        return

    cols = st.columns(len(comparisons), gap="medium")
    for col, result in zip(cols, comparisons):
        with col:
            if result.available and result.top1 is not None:
                pct = result.top1.probability * 100.0
                source_tag = "Dummy" if result.is_dummy else "Asli"
                _render_html(
                    f"""
<div class="pd-comp-card">
    <div>
        <div class="pd-comp-model-key">{html.escape(result.spec.key)} · {source_tag}</div>
        <div class="pd-comp-model-name">{html.escape(result.spec.name)}</div>
    </div>
    <div>
        <div class="pd-comp-pred-name">{html.escape(result.top1.display_name)}</div>
        <div class="pd-comp-pred-pct">{pct:.1f}%</div>
        <div class="pd-bar-track pd-bar-track-sm">
            <div class="pd-bar-fill-alt" style="width: {min(100.0, max(0.0, pct)):.2f}%;"></div>
        </div>
    </div>
</div>
                    """
                )
            else:
                reason = result.unavailable_reason or "Membutuhkan mode Citra + metadata"
                _render_html(
                    f"""
<div class="pd-comp-card pd-comp-card-disabled">
    <div>
        <div class="pd-comp-model-key">{html.escape(result.spec.key)}</div>
        <div class="pd-comp-model-name">{html.escape(result.spec.name)}</div>
    </div>
    <div class="pd-comp-unavailable">{html.escape(reason)}</div>
</div>
                    """
                )


def main() -> None:
    inject_custom_css()
    sidebar_state = render_sidebar()

    uploaded_file = sidebar_state["uploaded_file"]
    mode = sidebar_state["mode"]
    metadata = sidebar_state["metadata"]
    predict_clicked = sidebar_state["predict_clicked"]

    # Reset hasil prediksi apabila gambar dihapus atau diganti dengan gambar baru
    if uploaded_file is None:
        st.session_state.pop("last_file_id", None)
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("gradcam_image", None)
        render_empty_state(mode=mode)
        return

    file_id = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("last_file_id") != file_id:
        st.session_state["last_file_id"] = file_id
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("gradcam_image", None)

    try:
        input_image = load_uploaded_image(uploaded_file)
    except Exception as exc:
        st.error(f"Gagal membaca file citra: {exc}")
        return

    if predict_clicked:
        with st.spinner("Menjalankan klasifikasi dan membuat visualisasi Grad-CAM..."):
            bundle = run_inference_pipeline(
                image=input_image,
                mode=mode,
                metadata=metadata,
                use_dummy=USE_DUMMY_MODEL,
            )
            top1_class_idx = (
                CLASS_NAMES.index(bundle.primary.top1.class_name)
                if bundle.primary.top1 is not None
                else None
            )
            gradcam_img = generate_gradcam(
                image=input_image,
                model_key=GRADCAM_MODEL_KEY,
                target_class_idx=top1_class_idx,
                use_dummy=USE_DUMMY_MODEL,
            )

        st.session_state["prediction_result"] = bundle
        st.session_state["gradcam_image"] = gradcam_img

    bundle: Optional[InferenceBundle] = st.session_state.get("prediction_result")
    gradcam_img: Optional[Image.Image] = st.session_state.get("gradcam_image")

    if bundle is None or gradcam_img is None:
        render_preview_state(
            image=input_image,
            filename=uploaded_file.name,
            mode=mode,
            metadata=metadata,
        )
        return

    # 4 Bagian Output Berurutan setelah Prediksi diklik
    render_image_and_gradcam_row(input_image=input_image, gradcam_image=gradcam_img)
    render_primary_model_row(bundle=bundle)
    if bundle.primary.top1 is not None:
        render_disease_info_row(top1_class_name=bundle.primary.top1.class_name)
    render_comparison_models_row(comparisons=bundle.comparisons)


if __name__ == "__main__":
    main()
