"""Entry point utama aplikasi web Paddy Doctor (Streamlit)."""

from __future__ import annotations

import base64
import html
import io
from typing import Any, Dict, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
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
from src.inference import InferenceBundle, prediction_cache_key, run_inference_pipeline
from src.landing import landing_html
from src.model_registry import GRADCAM_MODEL_KEY, MODEL_REGISTRY, start_warmup
from src.ui_html import (
    comparison_table_html,
    disease_info_html,
    is_low_confidence,
    preview_summary_html,
    primary_result_html,
    progress_steps_html,
    scan_image_html,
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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,400;1,9..144,500&display=swap');

/* ===== Kanvas ===== */
:root {
    --pd-shadow-sm: 0 1px 2px rgba(28, 43, 14, 0.05), 0 8px 20px -12px rgba(28, 43, 14, 0.18);
    --pd-shadow-md: 0 2px 4px rgba(28, 43, 14, 0.06), 0 18px 36px -18px rgba(28, 43, 14, 0.32);
    --pd-shadow-lg: 0 30px 60px -30px rgba(28, 43, 14, 0.45);
}

/* Cahaya lembut di pojok kanan atas agar kanvas tidak datar */
[data-testid="stApp"] {
    background:
        radial-gradient(900px 520px at 100% 0%, rgba(198, 232, 108, 0.16) 0%, rgba(198, 232, 108, 0) 70%),
        #f4f6f0;
}

/* Kartu putih untuk hasil */
.pd-result,
.pd-table-wrap,
[data-testid="stMain"] [data-testid="stExpander"] details {
    background: #ffffff;
    border: 1px solid rgba(38, 56, 20, 0.06) !important;
    border-radius: 18px !important;
    box-shadow: var(--pd-shadow-sm);
}

.pd-result {
    padding: 1.4rem 1.5rem 1rem 1.5rem;
    background: linear-gradient(160deg, #3a561f 0%, #1f2e10 100%) !important;
    border-color: transparent !important;
    box-shadow: var(--pd-shadow-md);
}

.pd-result .pd-muted {
    color: #b9c7a6;
    font-size: 0.85rem;
}

.pd-result .pd-top1-name {
    color: #ffffff;
}

.pd-result .pd-top1-pct {
    color: #c6e86c;
}

.pd-result .pd-lowconf {
    color: #f3d77a;
}

.pd-result .pd-alt {
    padding: 0.55rem 0 0.1rem 0;
    border-top: 1px solid #e1e7da;
    margin-top: 0.55rem;
}

.pd-alt-row {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    font-size: 0.9rem;
    color: #465738;
    margin-bottom: 0.35rem;
}

.pd-table-wrap {
    padding: 0.4rem 1.1rem;
}

[data-testid="stMain"] [data-testid="stImage"] img {
    border-radius: 16px;
    box-shadow: var(--pd-shadow-md);
}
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
    font-family: 'Fraunces', Georgia, serif;
    font-size: 2.4rem;
    font-weight: 500;
    line-height: 1.1;
    letter-spacing: -0.01em;
    color: #1c2b0e;
    margin-bottom: 0.5rem;
}

.pd-h1 em {
    color: #66755a;
}

.pd-h2 {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 500;
    color: #1c2b0e;
    margin: 1.75rem 0 0.6rem 0;
}

/* ===== Sidebar ===== */
section[data-testid="stSidebar"] {
    border-right: none;
    background: linear-gradient(180deg, #2d4317 0%, #1f2e10 100%) !important;
    box-shadow: 8px 0 30px -20px rgba(18, 28, 8, 0.6);
}

section[data-testid="stSidebar"] > div {
    background: transparent !important;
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
    font-family: 'Fraunces', Georgia, serif;
    color: #c6e86c;
    font-size: 1.6rem;
    font-weight: 500;
    letter-spacing: -0.01em;
    margin-bottom: 0.75rem;
}

/* Tombol Upload: teks gelap di atas limau (hanya tombol utama, bukan "+" / hapus) */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
    width: 100%;
    background-color: #c6e86c !important;
    border: none !important;
    border-radius: 999px !important;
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
section[data-testid="stSidebar"] .stButton > button:not(:disabled) {
    background: linear-gradient(180deg, #d2ef80 0%, #bde05c 100%) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 10px 22px -12px rgba(198, 232, 108, 0.7);
}

section[data-testid="stSidebar"] .stButton > button {
    background-color: #c6e86c !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.6rem 1rem !important;
    margin-top: 0.5rem;
}

section[data-testid="stSidebar"] .stButton > button p {
    color: #1c2b0e !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {
    background: linear-gradient(180deg, #c9e870 0%, #b0d64e 100%) !important;
}

section[data-testid="stSidebar"] .stButton > button:disabled {
    background: rgba(255, 255, 255, 0.08) !important;
    box-shadow: none;
    cursor: not-allowed;
}

section[data-testid="stSidebar"] .stButton > button:disabled p {
    color: #9fb08c !important;
}

/* ===== Hasil Model Utama ===== */
.pd-top1-name {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 2.3rem;
    font-weight: 500;
    color: #1c2b0e;
    line-height: 1.2;
    margin-top: 0.2rem;
}

.pd-top1-pct {
    font-size: 1.25rem;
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
    display: block;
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
.pd-table tr,
.pd-table th,
.pd-table td {
    border: none !important;
}

.pd-table tr:last-child td {
    border-bottom: none !important;
}

[data-testid="stMain"] [data-testid="stExpander"] {
    margin-top: 0.75rem;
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
    background: #eef5e0;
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

/* ===== Kartu Model Utama: eyebrow, badge, bar ===== */
.pd-result-eyebrow {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #c6e86c;
    margin-bottom: 0.15rem;
}




.pd-rbar {
    height: 5px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    overflow: hidden;
    margin-top: 0.35rem;
}

.pd-rbar > div {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #a9d14a 0%, #c6e86c 100%);
}

.pd-result .pd-top1-pct { margin-bottom: 0.2rem; }
.pd-result .pd-alt { border-top-color: rgba(255, 255, 255, 0.12); }
.pd-result .pd-alt-row { color: #dfe9cf; }
.pd-result .pd-alt .pd-rbar > div { background: rgba(198, 232, 108, 0.55); }

/* ===== Kartu info penyakit ===== */
.pd-disease {
    background: linear-gradient(180deg, #eef6dc 0%, #e6f0d0 100%);
    border: 1px solid rgba(38, 56, 20, 0.08);
    border-radius: 18px;
    padding: 1.3rem 1.5rem;
    margin-top: 1.5rem;
    box-shadow: var(--pd-shadow-sm);
}

.pd-disease-head { display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }

.pd-disease-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 500;
    color: #1c2b0e;
}

.pd-disease-local { font-family: 'Source Sans Pro', sans-serif; font-size: 0.95rem; color: #465738; }

.pd-chip-cat {
    font-size: 0.75rem;
    font-weight: 700;
    color: #c6e86c;
    background: #263814;
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
}

.pd-disease-desc { font-size: 0.93rem; color: #34491f; margin: 0.6rem 0 1rem 0; line-height: 1.55; }

.pd-disease-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }

.pd-disease-col {
    background: rgba(255, 255, 255, 0.65);
    border-radius: 14px;
    padding: 0.9rem 1.1rem 0.4rem 1.1rem;
}

.pd-disease-sub {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #263814;
    margin-bottom: 0.4rem;
}

.pd-disease-col ul { margin: 0; padding-left: 1.1rem; }
.pd-disease-col li { font-size: 0.88rem; color: #34491f; margin-bottom: 0.45rem; line-height: 1.45; }

@media (max-width: 900px) { .pd-disease-grid { grid-template-columns: 1fr; } }

/* ===== Ringkasan sebelum prediksi ===== */
.pd-summary {
    background: #ffffff;
    border: 1px solid rgba(38, 56, 20, 0.06);
    border-radius: 18px;
    padding: 1rem 1.3rem;
    box-shadow: var(--pd-shadow-sm);
}

.pd-sum-row {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    font-size: 0.92rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid #eef2e9;
}

.pd-sum-row span:first-child { color: #66755a; }
.pd-sum-row span:last-child { color: #1c2b0e; font-weight: 600; text-align: right; word-break: break-all; }
.pd-summary .pd-muted { padding-top: 0.7rem; }

/* ===== Panel progres prediksi ===== */
.pd-scan {
    position: relative;
    border-radius: 18px;
    overflow: hidden;
    box-shadow: var(--pd-shadow-md);
    background: #263814;
}

.pd-scan img { display: block; width: 100%; height: auto; filter: saturate(0.85) brightness(0.92); }

.pd-scan-grid {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(198, 232, 108, 0.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(198, 232, 108, 0.12) 1px, transparent 1px);
    background-size: 28px 28px;
}

.pd-scan-line {
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    height: 70px;
    background: linear-gradient(180deg, rgba(198, 232, 108, 0) 0%, rgba(198, 232, 108, 0.28) 100%);
    border-bottom: 2px solid #c6e86c;
    box-shadow: 0 6px 18px rgba(198, 232, 108, 0.45);
    animation: pd-scan 1.8s ease-in-out infinite alternate;
}

@keyframes pd-scan {
    from { top: -70px; }
    to { top: calc(100% - 70px); }
}

.pd-progress {
    background: linear-gradient(160deg, #3a561f 0%, #1f2e10 100%);
    border-radius: 18px;
    padding: 1.4rem 1.5rem 1rem 1.5rem;
    box-shadow: var(--pd-shadow-md);
}

.pd-progress-eyebrow {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #c6e86c;
}

.pd-progress-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.5rem;
    color: #ffffff;
    margin: 0.2rem 0 0.9rem 0;
}

.pd-step {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.55rem 0;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 0.92rem;
}

.pd-step-dot {
    flex: none;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    border: 2px solid rgba(255, 255, 255, 0.22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.7rem;
    font-weight: 800;
    color: #1c2b0e;
}

.pd-step-label { flex: 1; color: #8fa07c; }
.pd-step-note { font-size: 0.78rem; color: #8fa07c; }

.pd-step-active .pd-step-dot {
    border-color: #c6e86c;
    background: #c6e86c;
    animation: pd-pulse 1.1s ease-out infinite;
}
.pd-step-active .pd-step-label { color: #ffffff; font-weight: 600; }
.pd-step-active .pd-step-note { color: #c6e86c; }

.pd-step-done .pd-step-dot { border-color: #c6e86c; background: #c6e86c; }
.pd-step-done .pd-step-dot::after { content: "✓"; }
.pd-step-done .pd-step-label { color: #dfe9cf; }

.pd-step-skip .pd-step-dot { border-style: dashed; }
.pd-step-skip .pd-step-label { color: #6f7f5f; text-decoration: line-through; }
.pd-step-skip .pd-step-note { font-style: italic; }

@keyframes pd-pulse {
    0% { box-shadow: 0 0 0 0 rgba(198, 232, 108, 0.55); }
    100% { box-shadow: 0 0 0 9px rgba(198, 232, 108, 0); }
}

/* ===== Tombol toggle sidebar: ikon panel + tooltip (Ctrl+B) ===== */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] {
    position: relative;
    width: 34px !important;
    height: 34px !important;
    border-radius: 9px !important;
    display: inline-flex !important;
    align-items: center;
    justify-content: center;
    transition: background-color 0.15s ease;
}

[data-testid="stSidebarCollapseButton"] button { background: rgba(255, 255, 255, 0.08) !important; color: #ffffff; }
[data-testid="stSidebarCollapseButton"] button:hover { background: rgba(255, 255, 255, 0.16) !important; }
[data-testid="stExpandSidebarButton"] { background: #263814 !important; color: #ffffff; box-shadow: var(--pd-shadow-sm); }
[data-testid="stExpandSidebarButton"]:hover { background: #34491f !important; }

[data-testid="stSidebarCollapseButton"] button > *,
[data-testid="stExpandSidebarButton"] > * {
    display: none !important;
}

/* ===== Transisi masuk: kartu naik pelan berurutan, bar terisi dari nol ===== */
@keyframes pd-rise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: none; }
}
@keyframes pd-fill { from { width: 0; } }
.pd-result, .pd-disease, .pd-table-wrap, .pd-summary, .pd-progress, .pd-scan,
[data-testid="stMain"] [data-testid="stImage"] {
    animation: pd-rise 0.55s cubic-bezier(0.2, 0.7, 0.2, 1) both;
}
[data-testid="stMain"] [data-testid="stColumn"]:nth-child(2) [data-testid="stImage"] { animation-delay: 0.08s; }
.pd-result { animation-delay: 0.16s; }
.pd-disease { animation-delay: 0.28s; }
.pd-table-wrap { animation-delay: 0.38s; }
.pd-summary { animation-delay: 0.08s; }
.pd-rbar > div, .pd-bar > div { animation: pd-fill 0.9s cubic-bezier(0.2, 0.7, 0.2, 1) 0.35s both; }
.pd-table tr:has(td) { animation: pd-rise 0.45s ease both; }
.pd-table tr:nth-child(2) { animation-delay: 0.44s; }
.pd-table tr:nth-child(3) { animation-delay: 0.50s; }
.pd-table tr:nth-child(4) { animation-delay: 0.56s; }
.pd-table tr:nth-child(5) { animation-delay: 0.62s; }
.pd-table tr:nth-child(6) { animation-delay: 0.68s; }
@media (prefers-reduced-motion: reduce) {
    .pd-result, .pd-disease, .pd-table-wrap, .pd-summary, .pd-progress, .pd-scan,
    [data-testid="stMain"] [data-testid="stImage"], .pd-rbar > div, .pd-bar > div, .pd-table tr {
        animation: none !important;
    }
}

/* Selama panel progres tampil, sembunyikan sisa elemen preview yang basi */
[data-testid="stMain"]:has(.pd-progress) [data-stale="true"] { display: none !important; }

/* Ikon: persegi panjang membulat dengan panel kiri terisi */
[data-testid="stSidebarCollapseButton"] button::before,
[data-testid="stExpandSidebarButton"]::before {
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 17px;
    height: 14px;
    border: 1.8px solid currentColor;
    border-radius: 4px;
    background: linear-gradient(90deg, currentColor 0 38%, transparent 38%);
    box-sizing: border-box;
}

/* Tooltip */
[data-testid="stSidebarCollapseButton"] button::after,
[data-testid="stExpandSidebarButton"]::after {
    content: "Toggle sidebar (Ctrl+B)";
    position: absolute;
    top: calc(100% + 8px);
    white-space: nowrap;
    font-size: 0.8rem;
    font-weight: 500;
    color: #1c2b0e;
    background: #ffffff;
    border-radius: 9px;
    padding: 0.4rem 0.7rem;
    box-shadow: 0 6px 20px -6px rgba(28, 43, 14, 0.35);
    opacity: 0;
    pointer-events: none;
    transform: translateY(-3px);
    transition: opacity 0.15s ease, transform 0.15s ease;
    z-index: 1000;
}

[data-testid="stSidebarCollapseButton"] button::after { right: 0; }
[data-testid="stExpandSidebarButton"]::after { left: 0; }

[data-testid="stSidebarCollapseButton"] button:hover::after,
[data-testid="stExpandSidebarButton"]:hover::after {
    opacity: 1;
    transform: translateY(0);
}
</style>
        """.replace("</style>", landing_css() + "</style>"),
        unsafe_allow_html=True,
    )


HERO_URL = "app/static/hero.jpg"


def landing_css() -> str:
    """Gaya konten pembuka. Ikut blok gaya global agar tidak basi; tata letak di-scope lewat :has."""
    return """
/* Aturan tata letak hanya aktif selama hero landing tampil (bukan sisa basi) */
[data-testid="stMainBlockContainer"]:has([data-stale="false"] .ld-hero) {
    padding: 0 !important;
    max-width: 100% !important;
}
/* Blok <style> tersembunyi tetap dapat jarak 16px; nolkan agar hero menempel ke atas */
[data-testid="stMainBlockContainer"]:has([data-stale="false"] .ld-hero) [data-testid="stVerticalBlock"] { gap: 0 !important; }
/* Begitu foto diunggah, landing lama langsung disembunyikan (tidak tampil pudar tanpa gaya) */
[data-stale="true"]:has(.ld) { display: none !important; }
.ld { color: #1c2b0e; }
.ld em { font-style: italic; }
.ld a { text-decoration: none !important; }

/* Hero selebar area utama, menempel ke atas, memudar ke latar di bawah */
.ld-hero {
    position: relative;
    min-height: 100vh;
    min-height: 100svh;
    background-color: #263814;
    background-size: cover;
    background-position: center 35%;
    display: flex;
    align-items: center;
    overflow: hidden;
}
.ld-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background:
        linear-gradient(90deg, rgba(18, 28, 8, 0.62) 0%, rgba(18, 28, 8, 0.15) 60%, rgba(18, 28, 8, 0) 100%),
        linear-gradient(180deg, rgba(18, 28, 8, 0.35) 0%, rgba(18, 28, 8, 0) 30%);
    /* Overlay gelap ikut memudar ke bawah agar tidak menyisakan garis di tepi */
    -webkit-mask-image: linear-gradient(180deg, #000 55%, transparent 88%);
    mask-image: linear-gradient(180deg, #000 55%, transparent 88%);
}
.ld-hero::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 45%;
    background: linear-gradient(180deg, rgba(244, 246, 240, 0) 0%, rgba(244, 246, 240, 0.6) 50%, #f4f6f0 85%);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    -webkit-mask-image: linear-gradient(180deg, transparent 0%, #000 60%);
    mask-image: linear-gradient(180deg, transparent 0%, #000 60%);
}
.ld-hero-inner {
    position: relative;
    z-index: 1;
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
    padding: 0 3rem 14vh 3rem;
}
.ld-eyebrow {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #c6e86c;
    margin-bottom: 1rem;
}
.ld-eyebrow-dark { color: #66755a; }
.ld-title {
    max-width: 900px;
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: clamp(2.4rem, 4.6vw, 4rem) !important;
    font-weight: 500 !important;
    line-height: 1.03 !important;
    letter-spacing: -0.02em;
    color: #ffffff !important;
    padding: 0 !important;
    margin: 0 0 1.1rem 0 !important;
}
.ld-title em { color: #dfe9cf; font-weight: 400; }
.ld-sub { font-size: 1.02rem; color: rgba(255, 255, 255, 0.82); max-width: 540px; margin-bottom: 1.8rem; }
.ld-ctas { display: flex; gap: 1.25rem; align-items: center; flex-wrap: wrap; }
.ld-hint { color: #c6e86c; font-weight: 600; font-size: 0.95rem; }
.ld-pill {
    display: inline-block;
    border-radius: 999px;
    padding: 0.7rem 1.35rem;
    font-weight: 600;
    font-size: 0.92rem;
    transition: background-color 0.15s ease;
}
.ld-pill-ghost {
    border: 1px solid rgba(255, 255, 255, 0.45);
    color: #ffffff !important;
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(6px);
}
.ld-pill-ghost:hover { background: rgba(255, 255, 255, 0.16); }

.ld-section { max-width: 1200px; margin: 0 auto; padding: 4rem 3rem 0 3rem; }
.ld-hero + .ld-section { padding-top: 1rem; }
.ld-head { display: grid; grid-template-columns: 1.1fr 1fr; gap: 2rem; align-items: end; margin-bottom: 2rem; }
.ld-h2 {
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: clamp(1.9rem, 3.2vw, 2.7rem) !important;
    font-weight: 500 !important;
    line-height: 1.05 !important;
    letter-spacing: -0.01em;
    color: #1c2b0e !important;
    padding: 0 !important;
    margin: 0 !important;
}
.ld-h2 em { color: #66755a; font-weight: 400; }
.ld-lead { font-size: 0.97rem; color: #465738; max-width: 440px; }

.ld-cards { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.9rem; }
.ld-card {
    background: linear-gradient(180deg, #ffffff 0%, #fbfcf8 100%);
    border: 1px solid rgba(38, 56, 20, 0.06);
    border-radius: 20px;
    padding: 1.3rem 1.2rem;
    display: flex;
    flex-direction: column;
    min-height: 220px;
    box-shadow: var(--pd-shadow-sm);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.ld-card:hover { transform: translateY(-3px); box-shadow: var(--pd-shadow-md); }
.ld-card-key {
    display: inline-block;
    align-self: flex-start;
    font-size: 0.72rem;
    font-weight: 700;
    color: #263814;
    background: #eaf0e2;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    margin-bottom: 1rem;
}
.ld-card-model { font-weight: 700; font-size: 1rem; color: #1c2b0e; }
.ld-card-note { font-size: 0.84rem; color: #66755a; margin-top: 0.35rem; flex-grow: 1; }
.ld-card-acc { font-family: 'Fraunces', Georgia, serif; font-size: 1.8rem; font-weight: 500; color: #263814; margin-top: 1rem; }
.ld-card-best {
    background: linear-gradient(160deg, #3a561f 0%, #22330f 100%);
    border-color: transparent;
    box-shadow: var(--pd-shadow-md);
}
.ld-card-best .ld-card-key { background: #c6e86c; }
.ld-card-best .ld-card-model { color: #ffffff; }
.ld-card-best .ld-card-note { color: #b9c7a6; }
.ld-card-best .ld-card-acc { color: #c6e86c; }

.ld-table-wrap {
    background: #ffffff;
    border: 1px solid rgba(38, 56, 20, 0.06);
    border-radius: 20px;
    padding: 0.5rem 1.3rem;
    overflow-x: auto;
    box-shadow: var(--pd-shadow-sm);
}
.ld-table { width: 100%; border-collapse: collapse; font-size: 0.94rem; }
.ld-table, .ld-table tr, .ld-table th, .ld-table td { border: none !important; }
.ld-table th {
    text-align: left;
    font-weight: 600;
    font-size: 0.8rem;
    color: #66755a;
    padding: 0.85rem 0.6rem;
    border-bottom: 1px solid #dfe6d6 !important;
}
.ld-table td { padding: 0.8rem 0.6rem; border-bottom: 1px solid #eef2e9 !important; }
.ld-table tr:last-child td { border-bottom: none !important; }
.ld-row-best td { font-weight: 700; background: linear-gradient(90deg, #eef5e2 0%, #f6f9f1 100%); }
.ld-foot { text-align: center; font-size: 0.8rem; color: #66755a; padding: 3rem 0 2rem 0; }

@media (max-width: 1100px) {
    .ld-hero-inner { padding: 0 1.5rem 14vh 1.5rem; }
    .ld-section { padding: 3rem 1.5rem 0 1.5rem; }
    .ld-head { grid-template-columns: 1fr; }
    .ld-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""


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


# Pintasan Ctrl/Cmd+B untuk membuka/menutup sidebar. Skrip jalan di iframe komponen
# (same-origin) lalu memasang listener sekali saja di dokumen induk.
_SIDEBAR_SHORTCUT_JS = """
<script>
const doc = window.parent.document;
if (!doc.__pdSidebarShortcut) {
  doc.__pdSidebarShortcut = true;
  doc.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "b" || e.altKey || e.shiftKey) return;
    const t = e.target;
    if (t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName))) return;
    const btn = doc.querySelector('[data-testid="stSidebarCollapseButton"] button')
      || doc.querySelector('[data-testid="stExpandSidebarButton"]');
    if (btn) { e.preventDefault(); btn.click(); }
  });
}
</script>
"""


def render_sidebar() -> Dict[str, Any]:
    """Sidebar: unggah foto, mode, metadata (hanya mode Citra + metadata), tombol Prediksi."""
    with st.sidebar:
        st.markdown('<div class="sidebar-brand-title">🌾 Paddy Doctor</div>', unsafe_allow_html=True)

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
        components.html(_SIDEBAR_SHORTCUT_JS, height=0)

    metadata = None if metadata_disabled else {"variety": variety, "age": int(age)}

    return {
        "uploaded_file": uploaded_file,
        "mode": mode,
        "metadata": metadata,
        "predict_clicked": predict_clicked,
    }


def render_empty_state() -> None:
    """Belum ada foto: hero + rekap hasil deck. Hilang begitu foto diunggah."""
    st.markdown(landing_html(HERO_URL), unsafe_allow_html=True)


def render_preview_state(image: Image.Image, filename: str, mode: str, metadata: Optional[Dict[str, Any]]) -> None:
    """Citra sudah diunggah, belum diprediksi: foto + ringkasan file/mode/metadata."""
    col_img, col_sum = st.columns([1, 1.2], gap="large")
    with col_img:
        st.image(image, width="stretch")
        st.caption(f"Resolusi citra: {image.width} × {image.height} px")
    with col_sum:
        st.markdown(preview_summary_html(filename, mode, metadata), unsafe_allow_html=True)


def _image_data_uri(image: Image.Image, max_side: int = 480) -> str:
    thumb = image.copy()
    thumb.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_prediction_with_progress(
    image: Image.Image, mode: str, metadata: Optional[Dict[str, Any]]
) -> Tuple[InferenceBundle, Image.Image]:
    """Menjalankan prediksi sambil menampilkan panel progres langsung (foto dipindai + tahap S1–S5)."""
    keys = sorted(MODEL_REGISTRY)
    labels = {k: MODEL_REGISTRY[k].display_name for k in keys}
    labels["CAM"] = "Grad-CAM"
    status = {k: "pending" for k in [*keys, "CAM"]}

    area = st.empty()
    with area.container():
        col_img, col_steps = st.columns([1, 1.2], gap="large")
        with col_img:
            st.markdown(scan_image_html(_image_data_uri(image)), unsafe_allow_html=True)
        with col_steps:
            steps_box = st.empty()

    def draw() -> None:
        steps_box.markdown(
            progress_steps_html([(labels[k], status[k]) for k in [*keys, "CAM"]]),
            unsafe_allow_html=True,
        )

    def on_progress(key: str, state: str) -> None:
        status[key] = "active" if state == "start" else state
        draw()

    draw()
    bundle = run_inference_pipeline(
        image=image, mode=mode, metadata=metadata, use_dummy=USE_DUMMY_MODEL, on_progress=on_progress
    )
    on_progress("CAM", "start")
    top1_class_idx = (
        CLASS_NAMES.index(bundle.primary.top1.class_name) if bundle.primary.top1 is not None else None
    )
    gradcam_img = generate_gradcam(
        image=image, model_key=GRADCAM_MODEL_KEY, target_class_idx=top1_class_idx, use_dummy=USE_DUMMY_MODEL
    )
    on_progress("CAM", "done")
    area.empty()
    return bundle, gradcam_img


def render_results(input_image: Image.Image, gradcam_image: Image.Image, bundle: InferenceBundle) -> None:
    """Hasil: citra | Grad-CAM | Model Utama, kartu info penyakit, lalu tabel S1–S5."""
    top1 = bundle.primary.top1
    low_confidence = top1 is not None and is_low_confidence(top1.probability)

    col_img, col_cam, col_result = st.columns([1, 1, 1.25], gap="medium")
    with col_img:
        st.image(input_image, width="stretch")
        st.caption(f"Citra input · {input_image.width} × {input_image.height} px")
    with col_cam:
        st.image(gradcam_image, width="stretch")
        st.caption("Grad-CAM · area yang paling memengaruhi prediksi")
    with col_result:
        st.markdown(
            primary_result_html(bundle.primary, low_confidence),
            unsafe_allow_html=True,
        )

    if top1 is not None:
        st.markdown(disease_info_html(get_disease_info(top1.class_name)), unsafe_allow_html=True)

    st.markdown('<div class="pd-h2">Perbandingan model</div>', unsafe_allow_html=True)
    st.markdown(comparison_table_html(bundle.primary, bundle.comparisons), unsafe_allow_html=True)


def main() -> None:
    # Panaskan torch & model di belakang layar sejak kunjungan pertama (sekali per server)
    start_warmup()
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
        st.session_state.pop("prediction_cache", None)
        render_empty_state()
        return

    file_id = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("last_file_id") != file_id:
        st.session_state["last_file_id"] = file_id
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("gradcam_image", None)
        # Cache hasil hanya berlaku untuk satu foto agar memori sesi tidak menumpuk
        st.session_state["prediction_cache"] = {}

    try:
        input_image = load_uploaded_image(uploaded_file)
    except Exception as exc:
        st.error(f"Gagal membaca file citra: {exc}")
        return

    if predict_clicked:
        cache: Dict[tuple, Tuple[InferenceBundle, Image.Image]] = st.session_state.setdefault(
            "prediction_cache", {}
        )
        key = prediction_cache_key(file_id, mode, metadata)
        if key not in cache:
            cache[key] = run_prediction_with_progress(input_image, mode, metadata)

        st.session_state["prediction_result"], st.session_state["gradcam_image"] = cache[key]

    bundle: Optional[InferenceBundle] = st.session_state.get("prediction_result")
    gradcam_img: Optional[Image.Image] = st.session_state.get("gradcam_image")

    if bundle is None or gradcam_img is None:
        render_preview_state(image=input_image, filename=uploaded_file.name, mode=mode, metadata=metadata)
        return

    render_results(input_image=input_image, gradcam_image=gradcam_img, bundle=bundle)

if __name__ == "__main__":
    main()
