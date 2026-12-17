"""Builder HTML konten pembuka (hero + hasil deck) di halaman prediksi; murni & mudah diuji."""

from __future__ import annotations

import html
import re

from src.deck_results import BEST_KEY, RESULTS

# URL statis relatif (mis. app/static/hero.jpg) — tanpa kutip/kurung agar aman di style
_SAFE_URL = re.compile(r"[A-Za-z0-9_./-]+\.(?:jpg|jpeg|png|webp)")


def fmt_num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def fmt_pct(fraction: float) -> str:
    return fmt_num(fraction * 100, 2) + "%"


def _hero(hero_url: str) -> str:
    # Gradien ditumpuk di atas foto agar baris paling bawah pasti sewarna latar halaman
    fade = "linear-gradient(180deg,rgba(244,246,240,0) 72%,#f4f6f0 97%)"
    bg = f"background-image:{fade},url('{hero_url}');" if _SAFE_URL.fullmatch(hero_url) else ""
    return (
        f'<section class="ld-hero" style="{bg}"><div class="ld-hero-inner">'
        '<div class="ld-eyebrow">FP Data Mining · Kelompok 7</div>'
        '<div class="ld-title">Multimodal Ensemble Learning<br>'
        "<em>untuk Penyakit Daun Padi</em></div>"
        '<div class="ld-sub">Klasifikasi 10 penyakit dari citra daun dan metadata agronomis '
        "(varietas &amp; umur tanaman).</div>"
        '<div class="ld-ctas">'
        '<span class="ld-hint">← Unggah foto daun di sidebar untuk mulai</span>'
        '<a class="ld-pill ld-pill-ghost" href="#hasil" target="_self">Lihat hasil ↓</a>'
        "</div></div></section>"
    )


def _cards() -> str:
    cards = "".join(
        f'<div class="ld-card{" ld-card-best" if r.key == BEST_KEY else ""}">'
        f'<div class="ld-card-key">{html.escape(r.key)}</div>'
        f'<div class="ld-card-model">{html.escape(r.model)}</div>'
        f'<div class="ld-card-note">{html.escape(r.note)}</div>'
        f'<div class="ld-card-acc">{fmt_pct(r.accuracy)}</div>'
        "</div>"
        for r in RESULTS
        if r.key != "Baseline"
    )
    return (
        '<section class="ld-section"><div class="ld-head">'
        '<div><div class="ld-eyebrow ld-eyebrow-dark">Skenario</div>'
        '<div class="ld-h2">Lima skenario,<br><em>satu ensemble</em></div></div>'
        '<div class="ld-lead">Dari CNN sederhana sampai fusi Swin-Tiny dengan metadata. '
        "S5 menggabungkan probabilitas lima base model dengan soft voting.</div>"
        f'</div><div class="ld-cards">{cards}</div></section>'
    )


def _table() -> str:
    rows = "".join(
        f'<tr class="ld-row{" ld-row-best" if r.key == BEST_KEY else ""}">'
        f"<td>{html.escape(r.key)}</td><td>{html.escape(r.model)}</td>"
        f"<td>{fmt_pct(r.accuracy)}</td><td>{fmt_num(r.macro_f1, 3)}</td>"
        f"<td>{fmt_num(r.nodup_accuracy * 100, 1)}%</td><td>{fmt_num(r.f1_bacterial, 1)}</td></tr>"
        for r in RESULTS
    )
    return (
        '<section class="ld-section" id="hasil"><div class="ld-head">'
        '<div><div class="ld-eyebrow ld-eyebrow-dark">Evaluasi</div>'
        '<div class="ld-h2">Rekap <em>hasil</em></div></div>'
        '<div class="ld-lead">Test set 1.562 citra (split 70/15/15, seed 42). '
        "Skor Kaggle: 98,27% privat · 98,35% publik.</div></div>"
        '<div class="ld-table-wrap"><table class="ld-table">'
        "<tr><th>Skenario</th><th>Model</th><th>Akurasi</th><th>Macro-F1</th>"
        "<th>Tanpa near-dup</th><th>F1 bakteri</th></tr>"
        f"{rows}</table></div></section>"
    )


def _footer() -> str:
    return '<footer class="ld-foot">FP Data Mining (T) · Teknik Informatika ITS · Kelompok 7</footer>'


def landing_html(hero_url: str) -> str:
    """Konten pembuka halaman prediksi; hanya tampil selama belum ada foto diunggah."""
    return '<div class="ld">' + _hero(hero_url) + _cards() + _table() + _footer() + "</div>"
