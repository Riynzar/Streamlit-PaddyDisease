"""Builder HTML murni untuk panel hasil (tanpa dependensi Streamlit, mudah diuji)."""

from __future__ import annotations

import html
from typing import List

from src.inference import ModelPredictionResult

# Di bawah ambang ini, hasil Top-1 ditandai "keyakinan rendah"
LOW_CONFIDENCE_THRESHOLD = 0.5


def is_low_confidence(probability: float) -> bool:
    return probability < LOW_CONFIDENCE_THRESHOLD


def _pct(probability: float) -> float:
    return min(100.0, max(0.0, probability * 100.0))


def primary_result_html(primary: ModelPredictionResult, low_confidence: bool) -> str:
    """Blok hasil Model Utama: nama model, kelas Top-1 besar + %, Top-2/3 sebagai baris polos."""
    top1 = primary.top1
    if top1 is None:
        return ""

    lowconf = ' <span class="pd-lowconf">keyakinan rendah</span>' if low_confidence else ""
    # Bobot tidak ditemukan -> hasil palsu; wajib terlihat agar tidak dikira hasil model asli
    dummy = ' · <span class="pd-lowconf">model dummy</span>' if primary.is_dummy else ""
    alts = "".join(
        f'<div class="pd-alt"><span>{html.escape(p.display_name)}</span>'
        f"<span>{_pct(p.probability):.1f}%</span></div>"
        for p in primary.top_predictions[1:3]
    )
    return (
        '<div class="pd-result">'
        f'<div class="pd-muted">{html.escape(primary.spec.display_name)}{dummy}</div>'
        f'<div class="pd-top1-name">{html.escape(top1.display_name)}</div>'
        f'<div class="pd-top1-pct">{_pct(top1.probability):.1f}%{lowconf}</div>'
        f"{alts}"
        "</div>"
    )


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

    classes = []
    if is_primary:
        classes.append("pd-row-primary")
    elif primary.top1 is not None and result.top1.class_name == primary.top1.class_name:
        classes.append("pd-row-agree")
    cls_attr = f' class="{" ".join(classes)}"' if classes else ""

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
