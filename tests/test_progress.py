from src.config import MODE_IMAGE_ONLY
from src.inference import run_inference_pipeline
from src.ui_html import progress_steps_html, scan_image_html
from PIL import Image


def test_pipeline_reports_progress_per_model():
    events = []
    img = Image.new("RGB", (64, 64), (60, 120, 40))
    run_inference_pipeline(img, MODE_IMAGE_ONLY, None, use_dummy=True, on_progress=lambda k, s: events.append((k, s)))
    keys = {k for k, _ in events}
    assert keys == {"S1", "S2", "S3", "S4", "S5"}
    for key in keys:
        statuses = [s for k, s in events if k == key]
        assert statuses[0] == "start" and statuses[-1] in {"done", "skip"}
    # Mode citra: S4 & S5 butuh metadata -> dilewati
    assert ("S4", "skip") in events and ("S5", "skip") in events
    assert ("S3", "done") in events


def test_progress_steps_html_marks_each_status():
    out = progress_steps_html(
        [("S1 — CNN", "done"), ("S2 — ResNet", "active"), ("S4 — Fusi", "skip"), ("Grad-CAM", "pending")]
    )
    assert out.count('class="pd-step pd-step-done"') == 1
    assert out.count('class="pd-step pd-step-active"') == 1
    assert out.count('class="pd-step pd-step-skip"') == 1
    assert out.count('class="pd-step pd-step-pending"') == 1
    assert "dilewati" in out
    assert "\n" not in out


def test_progress_steps_escape_labels():
    assert "<b>" not in progress_steps_html([("<b>x</b>", "done")])


def test_scan_image_html_only_accepts_data_uri():
    assert 'src="data:image/jpeg;base64,AAA="' in scan_image_html("data:image/jpeg;base64,AAA=")
    assert "javascript" not in scan_image_html('javascript:alert(1)')
