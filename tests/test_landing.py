from src.deck_results import RESULTS
from src.landing import fmt_num, fmt_pct, landing_html

HERO = "app/static/hero.jpg"


def test_fmt_pct_uses_decimal_comma():
    assert fmt_pct(0.9795) == "97,95%"
    assert fmt_pct(0.8803) == "88,03%"


def test_fmt_num_uses_decimal_comma():
    assert fmt_num(0.977, 3) == "0,977"
    assert fmt_num(98.3, 1) == "98,3"


def test_results_match_deck_recap():
    by_key = {r.key: r for r in RESULTS}
    assert [r.key for r in RESULTS] == ["Baseline", "S1", "S2", "S3", "S4", "S5"]
    assert by_key["S4"].model.startswith("Swin-Tiny")
    assert by_key["S5"].accuracy == 0.9795


def test_landing_is_part_of_the_prediction_page():
    # Satu halaman saja: tidak ada link ke halaman lain, hanya anchor ke rekap
    page = landing_html(HERO)
    assert "?page=" not in page
    assert 'href="#hasil"' in page
    assert "sidebar" in page


def test_hero_uses_static_url():
    page = landing_html(HERO)
    assert "url('app/static/hero.jpg')" in page


def test_no_metric_strip_and_no_heading_tags():
    # Kotak metrik dihapus; heading pakai div agar Streamlit tidak menambah ikon link
    page = landing_html(HERO)
    assert "ld-stats" not in page
    assert "<h1" not in page and "<h2" not in page


def test_landing_shows_every_scenario():
    page = landing_html(HERO)
    assert "97,95%" in page
    assert "98,27%" in page
    for key in ["S1", "S2", "S3", "S4", "S5"]:
        assert f'<div class="ld-card-key">{key}</div>' in page


def test_recap_table_rows_and_best_highlighted():
    page = landing_html(HERO)
    assert page.count('<tr class="ld-row') == 6
    assert '<tr class="ld-row ld-row-best"><td>S5</td>' in page


def test_hero_uri_is_escaped():
    page = landing_html('x");background:red;("')
    assert 'x");background' not in page


def test_no_blank_lines_or_indentation():
    # Markdown Streamlit mengubah baris kosong / indentasi menjadi blok kode
    page = landing_html(HERO)
    assert "\n" not in page
