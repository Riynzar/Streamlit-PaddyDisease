"""Entry point utama aplikasi web Paddy Doctor (Streamlit)."""

from __future__ import annotations

import html
import io
from typing import Any, Dict, Optional, Tuple

import streamlit as st
from PIL import Image, ImageOps

from src.config import (
    AGE_DEFAULT,
    AGE_MAX,
    AGE_MIN,
    CLASS_NAMES,
    MODE_IMAGE_ONLY,
    PREDICTION_MODES,
    USE_DUMMY_MODEL,
    VARIETIES,
)
from src.disease_info import get_disease_info
from src.gradcam_utils import generate_gradcam
from src.inference import InferenceBundle, run_inference_pipeline
from src.model_registry import GRADCAM_MODEL_KEY
from src.ui_html import comparison_table_html, is_low_confidence, primary_result_html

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
/* ===== Kanvas ===== */
.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 4rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}

header[data-testid="stHeader"] {
    background-color: transparent;
}

.pd-h1 {
    font-size: 1.6rem;
    font-weight: 800;
    color: #1c2b0e;
    margin-bottom: 0.3rem;
}

.pd-h2 {
    font-size: 1.05rem;
    font-weight: 700;
    color: #1c2b0e;
    margin: 1.75rem 0 0.6rem 0;
}

.pd-muted {
    font-size: 0.92rem;
    color: #66755a;
}

/* ===== Sidebar ===== */
section[data-testid="stSidebar"] {
    border-right: none;
}

/* Tombol collapse bawaan melayang di kanan atas, tidak mendorong judul */
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    position: absolute;
    top: 0.75rem;
    right: 0.75rem;
    height: auto;
    padding: 0;
    z-index: 1001;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.5rem;
}

.sidebar-brand-title {
    color: #c6e86c;
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-bottom: 0.75rem;
}

/* Tombol Upload: teks gelap di atas limau (hanya tombol utama, bukan "+" / hapus) */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
    width: 100%;
    background-color: #c6e86c !important;
    border: none !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] * {
    color: #1c2b0e !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-borderlessIcon"] * {
    color: #c6e86c !important;
}

section[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] {
    border-radius: 8px;
}

.sidebar-warning,
.sidebar-error {
    font-size: 0.8rem;
    margin: -0.25rem 0 0.5rem 0;
}

.sidebar-warning {
    color: #f3d77a;
}

.sidebar-error {
    color: #ffb4a8;
}

/* Tombol Prediksi */
section[data-testid="stSidebar"] .stButton > button {
    background-color: #c6e86c !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1rem !important;
    margin-top: 0.5rem;
}

section[data-testid="stSidebar"] .stButton > button p {
    color: #1c2b0e !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {
    background-color: #b5db56 !important;
}

section[data-testid="stSidebar"] .stButton > button:disabled {
    background-color: rgba(255, 255, 255, 0.08) !important;
    cursor: not-allowed;
}

section[data-testid="stSidebar"] .stButton > button:disabled p {
    color: #9fb08c !important;
}

/* ===== Hasil Model Utama ===== */
.pd-top1-name {
    font-size: 1.6rem;
    font-weight: 800;
    color: #1c2b0e;
    line-height: 1.2;
    margin-top: 0.2rem;
}

.pd-top1-pct {
    font-size: 1.1rem;
    font-weight: 700;
    color: #263814;
    margin-bottom: 1rem;
}

.pd-lowconf {
    font-size: 0.8rem;
    font-weight: 600;
    color: #8a6a00;
    margin-left: 0.4rem;
}

.pd-alt {
    display: flex;
    justify-content: space-between;
    font-size: 0.92rem;
    color: #465738;
    padding: 0.35rem 0;
    border-top: 1px solid #e1e7da;
}

/* ===== Tabel perbandingan S1–S5 ===== */
.pd-table-wrap {
    overflow-x: auto;
}

.pd-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
    color: #1c2b0e;
}

/* Streamlit memberi border penuh pada tabel markdown: sisakan garis antar-baris saja */
.pd-table,
.pd-table th,
.pd-table td {
    border: none !important;
}

.pd-table th {
    text-align: left;
    font-weight: 600;
    color: #66755a;
    border-bottom: 1px solid #cfd8c6 !important;
    padding: 0.45rem 0.6rem;
}

.pd-table td {
    border-bottom: 1px solid #e1e7da !important;
    padding: 0.55rem 0.6rem;
    vertical-align: middle;
}

.pd-table th:last-child,
.pd-table td:last-child {
    width: 34%;
}

.pd-row-primary td {
    font-weight: 700;
}

.pd-row-agree td {
    background-color: #f1f6ea;
}

.pd-row-off td {
    color: #9aa58f;
}

.pd-pct {
    display: inline-block;
    min-width: 3.4rem;
}

.pd-bar {
    display: inline-block;
    vertical-align: middle;
    width: calc(100% - 4rem);
    height: 4px;
    background-color: #e6ece0;
    border-radius: 2px;
}

.pd-bar > div {
    height: 100%;
    background-color: #263814;
    border-radius: 2px;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_image(uploaded_file: Any) -> Image.Image:
    """Membaca file unggahan menjadi objek PIL RGB dengan koreksi orientasi EXIF."""
    raw_bytes = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(raw_bytes))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _parse_age(raw: str) -> Tuple[int, Optional[str]]:
    """Mengubah input teks umur menjadi int. Mengembalikan (umur, pesan_error_atau_None)."""
    text = (raw or "").strip()
    if not text:
        return AGE_DEFAULT, "Umur tanaman wajib diisi."
    if not text.isdigit():
        return AGE_DEFAULT, "Umur tanaman harus berupa bilangan bulat positif (mis. 60)."
    age = int(text)
    if age <= 0:
        return AGE_DEFAULT, "Umur tanaman harus lebih dari 0 hari."
    return age, None


def render_sidebar() -> Dict[str, Any]:
    """Sidebar: unggah foto, mode, metadata (hanya mode Citra + metadata), tombol Prediksi."""
    with st.sidebar:
        st.markdown('<div class="sidebar-brand-title">Paddy Doctor</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Foto daun", type=["jpg", "jpeg", "png"])
        mode = st.radio("Mode", options=PREDICTION_MODES, index=0)

        metadata_disabled = mode == MODE_IMAGE_ONLY
        variety = st.session_state.get("saved_variety", VARIETIES[0])
        age_raw = st.session_state.get("saved_age_raw", str(AGE_DEFAULT))
        age, age_error = _parse_age(age_raw)
        if not metadata_disabled:
            # Nilai metadata disimpan di session_state agar tidak hilang saat mode diganti
            # (Streamlit menghapus state widget yang tidak dirender).
            if "variety_input" not in st.session_state:
                st.session_state["variety_input"] = variety
            if "age_input" not in st.session_state:
                st.session_state["age_input"] = age_raw
            variety = st.selectbox("Varietas", options=VARIETIES, key="variety_input")
            age_raw = st.text_input("Umur tanaman (hari)", key="age_input")
            st.session_state["saved_variety"] = variety
            st.session_state["saved_age_raw"] = age_raw
            age, age_error = _parse_age(age_raw)
            if age_error:
                st.markdown(
                    f'<div class="sidebar-error">{html.escape(age_error)}</div>',
                    unsafe_allow_html=True,
                )
            elif not (AGE_MIN <= age <= AGE_MAX):
                st.markdown(
                    f'<div class="sidebar-warning">Di luar rentang data latih ({AGE_MIN}–{AGE_MAX} hari).</div>',
                    unsafe_allow_html=True,
                )

        predict_clicked = st.button(
            "Prediksi",
            width="stretch",
            disabled=uploaded_file is None or (not metadata_disabled and age_error is not None),
        )

    metadata = None if metadata_disabled else {"variety": variety, "age": int(age)}

    return {
        "uploaded_file": uploaded_file,
        "mode": mode,
        "metadata": metadata,
        "predict_clicked": predict_clicked,
    }


def render_empty_state() -> None:
    """Belum ada citra: satu judul + satu kalimat."""
    st.markdown(
        '<div class="pd-h1">Klasifikasi penyakit daun padi</div>'
        '<div class="pd-muted">Unggah foto daun padi di sidebar untuk mulai.</div>',
        unsafe_allow_html=True,
    )


def render_preview_state(image: Image.Image) -> None:
    """Citra sudah diunggah, belum diprediksi: foto + satu baris."""
    col_img, _ = st.columns([1, 1.2])
    with col_img:
        st.image(image, width="stretch")
        st.markdown('<div class="pd-muted">Klik Prediksi untuk menganalisis.</div>', unsafe_allow_html=True)


def render_results(input_image: Image.Image, gradcam_image: Image.Image, bundle: InferenceBundle) -> None:
    """Hasil: citra | Grad-CAM | Model Utama, lalu tabel S1–S5, lalu info penyakit terlipat."""
    top1 = bundle.primary.top1
    low_confidence = top1 is not None and is_low_confidence(top1.probability)

    col_img, col_cam, col_result = st.columns([1, 1, 1.25], gap="medium")
    with col_img:
        st.image(input_image, width="stretch")
        st.caption("Input")
    with col_cam:
        st.image(gradcam_image, width="stretch")
        st.caption("Grad-CAM")
    with col_result:
        st.markdown(primary_result_html(bundle.primary, low_confidence), unsafe_allow_html=True)

    st.markdown('<div class="pd-h2">Perbandingan model</div>', unsafe_allow_html=True)
    st.markdown(comparison_table_html(bundle.primary, bundle.comparisons), unsafe_allow_html=True)

    if top1 is not None:
        info = get_disease_info(top1.class_name)
        with st.expander(f"Gejala & penanganan — {info['name']}"):
            st.markdown(info["description"])
            st.markdown("**Gejala**\n" + "\n".join(f"- {item}" for item in info["symptoms"]))
            st.markdown("**Penanganan**\n" + "\n".join(f"- {item}" for item in info["treatment"]))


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
        render_empty_state()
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
        render_preview_state(image=input_image)
        return

    render_results(input_image=input_image, gradcam_image=gradcam_img, bundle=bundle)

if __name__ == "__main__":
    main()
