from typing import List, Optional, Tuple

from src.inference import ClassPrediction, ModelPredictionResult
from src.model_registry import ModelSpec
from src.ui_html import comparison_table_html, is_low_confidence, primary_result_html


def make_result(
    key: str,
    preds: List[Tuple[str, float]],
    name: Optional[str] = None,
    available: bool = True,
    unavailable_reason: Optional[str] = None,
) -> ModelPredictionResult:
    spec = ModelSpec(
        key=key,
        name=name or f"Model {key}",
        weight_filename="x",
        requires_metadata=False,
        model_type="pytorch",
        description="",
    )
    top = [ClassPrediction(class_name=c.lower(), display_name=c, probability=p) for c, p in preds]
    return ModelPredictionResult(
        spec=spec,
        available=available,
        is_dummy=False,
        top_predictions=top,
        all_probabilities={},
        unavailable_reason=unavailable_reason,
    )


def test_primary_shows_top1_and_percent():
    out = primary_result_html(make_result("S3", [("Blast", 0.734), ("Normal", 0.2)]), low_confidence=False)
    assert "Blast" in out
    assert "73.4%" in out
    assert "keyakinan rendah" not in out


def test_primary_low_confidence_label():
    out = primary_result_html(make_result("S3", [("Blast", 0.3)]), low_confidence=True)
    assert "keyakinan rendah" in out


def test_primary_empty_predictions_returns_empty():
    assert primary_result_html(make_result("S3", []), low_confidence=False) == ""


def test_table_rows_sorted_and_primary_marked():
    primary = make_result("S3", [("Blast", 0.5)])
    comps = [make_result("S2", [("Blast", 0.4)]), make_result("S1", [("Normal", 0.9)])]
    out = comparison_table_html(primary, comps)
    assert out.index("S1") < out.index("S2") < out.index("S3")
    assert out.count("(utama)") == 1
    assert out.count("pd-row-primary") == 1


def test_table_agree_rows():
    primary = make_result("S3", [("Blast", 0.5)])
    comps = [make_result("S1", [("Blast", 0.6)]), make_result("S2", [("Normal", 0.7)])]
    out = comparison_table_html(primary, comps)
    assert out.count("pd-row-agree") == 1


def test_table_unavailable_row():
    primary = make_result("S3", [("Blast", 0.5)])
    off = make_result("S4", [], available=False, unavailable_reason=None)
    out = comparison_table_html(primary, [off])
    assert "butuh metadata" in out
    assert "pd-row-off" in out


def test_table_no_comparisons():
    out = comparison_table_html(make_result("S3", [("Blast", 0.5)]), [])
    assert out.count("<tr") == 2


def test_escapes_names():
    primary = make_result("S3", [("Blast", 0.5)], name="A<b>&")
    out = comparison_table_html(primary, []) + primary_result_html(primary, low_confidence=False)
    assert "A&lt;b&gt;&amp;" in out
    assert "A<b>" not in out


def test_threshold_is_strict():
    assert is_low_confidence(0.5) is False
    assert is_low_confidence(0.4999) is True


def test_dummy_results_are_labelled():
    primary = make_result("S3", [("Blast", 0.5)])
    primary = primary.__class__(**{**primary.__dict__, "is_dummy": True})
    real = make_result("S1", [("Blast", 0.6)])
    table = comparison_table_html(primary, [real])
    assert table.count("(dummy)") == 1
    assert "model dummy" in primary_result_html(primary, low_confidence=False)


def test_real_results_have_no_dummy_label():
    primary = make_result("S3", [("Blast", 0.5)])
    out = comparison_table_html(primary, []) + primary_result_html(primary, low_confidence=False)
    assert "dummy" not in out
