"""Builder HTML murni untuk panel hasil (tanpa dependensi Streamlit, mudah diuji)."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple

from src.inference import ModelPredictionResult

# Di bawah ambang ini, hasil Top-1 ditandai "keyakinan rendah"
LOW_CONFIDENCE_THRESHOLD = 0.5


def is_low_confidence(probability: float) -> bool:
    return probability < LOW_CONFIDENCE_THRESHOLD


def _pct(probability: float) -> float:
    return min(100.0, max(0.0, probability * 100.0))


def _rbar(pct: float) -> str:
    return f'<div class="pd-rbar"><div style="width:{pct:.1f}%"></div></div>'


def _meta_text(metadata: Optional[Dict[str, Any]]) -> str:
    return f"{metadata['variety']} · {int(metadata['age'])} hari" if metadata else ""


def primary_result_html(
    primary: ModelPredictionResult,
    low_confidence: bool,
) -> str:
    """Kartu Model Utama: label, nama model, Top-1 besar + bar, #2/#3 + bar."""
    top1 = primary.top1
    if top1 is None:
        return ""

    lowconf = ' <span class="pd-lowconf">keyakinan rendah</span>' if low_confidence else ""
    top_pct = _pct(top1.probability)
    alts = "".join(
        f'<div class="pd-alt"><div class="pd-alt-row"><span>#{rank} {html.escape(p.display_name)}</span>'
        f"<span>{_pct(p.probability):.1f}%</span></div>{_rbar(_pct(p.probability))}</div>"
        for rank, p in enumerate(primary.top_predictions[1:3], start=2)
    )
    return (
        '<div class="pd-result">'
        '<div class="pd-result-eyebrow">Model utama · Top-3</div>'
        f'<div class="pd-muted">{html.escape(primary.spec.display_name)}</div>'
        f'<div class="pd-top1-name">{html.escape(top1.display_name)}</div>'
        f'<div class="pd-top1-pct">{top_pct:.1f}%{lowconf}</div>'
        f"{_rbar(top_pct)}"
        f"{alts}"
        "</div>"
    )


def disease_info_html(info: Dict[str, Any]) -> str:
    """Kartu info penyakit: nama + nama lokal, kategori, deskripsi, gejala & saran berdampingan."""
    name = info.get("name", "")
    local = info.get("local_name", "")
    local_html = (
        f' <span class="pd-disease-local">({html.escape(local)})</span>'
        if local and local.lower() != name.lower()
        else ""
    )
    symptoms = "".join(f"<li>{html.escape(x)}</li>" for x in info.get("symptoms", []))
    treatment = "".join(f"<li>{html.escape(x)}</li>" for x in info.get("treatment", []))
    return (
        '<div class="pd-disease">'
        '<div class="pd-disease-head">'
        f'<div class="pd-disease-title">Tentang {html.escape(name)}{local_html}</div>'
        f'<span class="pd-chip-cat">{html.escape(info.get("category", ""))}</span></div>'
        f'<div class="pd-disease-desc">{html.escape(info.get("description", ""))}</div>'
        '<div class="pd-disease-grid">'
        f'<div class="pd-disease-col"><div class="pd-disease-sub">Gejala khas</div><ul>{symptoms}</ul></div>'
        f'<div class="pd-disease-col"><div class="pd-disease-sub">Saran penanganan awal</div><ul>{treatment}</ul></div>'
        "</div></div>"
    )


def preview_summary_html(filename: str, mode: str, metadata: Optional[Dict[str, Any]]) -> str:
    """Ringkasan sebelum prediksi: nama file, mode, dan metadata (jika ada)."""
    rows = [("File", filename), ("Mode", mode)]
    if metadata:
        rows.append(("Metadata", _meta_text(metadata)))
    items = "".join(
        f'<div class="pd-sum-row"><span>{k}</span><span>{html.escape(v)}</span></div>' for k, v in rows
    )
    return f'<div class="pd-summary">{items}<div class="pd-muted">Klik Prediksi untuk menganalisis.</div></div>'


def _row_html(result: ModelPredictionResult, primary: ModelPredictionResult) -> str:
    is_primary = result is primary
    model = html.escape(result.spec.display_name) + (" (utama)" if is_primary else "")
    if result.is_dummy:
        model += " (dummy)"

    if not result.available or result.top1 is None:
        return (
            f'<tr class="pd-row-off"><td>{model}</td>'
            "<td>butuh metadata</td><td></td></tr>"
        )

    cls_attr = ' class="pd-row-primary"' if is_primary else ""

    pct = _pct(result.top1.probability)
    return (
        f"<tr{cls_attr}><td>{model}</td>"
        f"<td>{html.escape(result.top1.display_name)}</td>"
        f'<td><span class="pd-pct">{pct:.1f}%</span>'
        f'<div class="pd-bar"><div style="width:{pct:.1f}%"></div></div></td></tr>'
    )


def comparison_table_html(
    primary: ModelPredictionResult,
    comparisons: List[ModelPredictionResult],
) -> str:
    """Tabel perbandingan S1–S5 (Model · Prediksi · Keyakinan), diurutkan menurut kunci model."""
    results = sorted([primary, *comparisons], key=lambda r: r.spec.key)
    rows = "".join(_row_html(r, primary) for r in results)
    return (
        '<div class="pd-table-wrap"><table class="pd-table">'
        "<tr><th>Model</th><th>Prediksi</th><th>Keyakinan</th></tr>"
        f"{rows}</table></div>"
    )


_STEP_NOTE = {"done": "", "active": "berjalan…", "pending": "", "skip": "dilewati"}
_DATA_IMAGE = re.compile(r"data:image/(?:jpeg|png);base64,[A-Za-z0-9+/=]+")


def progress_steps_html(steps: List[Tuple[str, str]]) -> str:
    """Daftar tahap prediksi; status per tahap: done | active | pending | skip."""
    rows = "".join(
        f'<div class="pd-step pd-step-{status}"><span class="pd-step-dot"></span>'
        f'<span class="pd-step-label">{html.escape(label)}</span>'
        f'<span class="pd-step-note">{_STEP_NOTE.get(status, "")}</span></div>'
        for label, status in steps
    )
    return (
        '<div class="pd-progress"><div class="pd-progress-eyebrow">Menganalisis daun</div>'
        f'<div class="pd-progress-title">Menjalankan lima skenario</div>{rows}</div>'
    )


def scan_image_html(image_uri: str) -> str:
    """Foto daun dengan garis pindai beranimasi (hanya menerima data URI gambar)."""
    src = image_uri if _DATA_IMAGE.fullmatch(image_uri) else ""
    return (
        f'<div class="pd-scan"><img src="{src}" alt="Foto daun">'
        '<div class="pd-scan-grid"></div><div class="pd-scan-line"></div></div>'
    )
