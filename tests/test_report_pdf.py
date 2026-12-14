"""Tests de la mise en page du rapport PDF (sans navigateur)."""
import pytest

from src.reporting import report_pdf


def test_lists_glued_to_a_paragraph_are_separated():
    text = "Intro :\n1. un\n2. deux\n\n```\nx :\n- pas une liste\n```"
    out = report_pdf.add_blank_lines_before_lists(text)
    assert out.startswith("Intro :\n\n1. un\n2. deux")
    assert "x :\n- pas une liste" in out  # rien ne change dans un bloc de code


# Le rapport n'est pas sur GitHub (D19) : ce test ne tourne que sur les PC qui l'ont.
@pytest.mark.skipif(not report_pdf.REPORT.exists(), reason="rapport absent (non versionné, D19)")
def test_html_has_cover_page_figures_and_breakable_hashes():
    html = report_pdf.build_html(report_pdf.REPORT)
    assert 'class="cover-end"' in html
    assert "Mohammed AMEKSA" in html
    assert html.count("<img") == 8
    assert '<code class="long">d1513ec63b385506' in html


def test_compact_mode_has_no_cover_page(tmp_path):
    source = tmp_path / "fiche.md"
    source.write_text("# Fiche\n\n| | |\n|---|---|\n| a | b |\n\n---\n\n## 1. Partie\n\ntexte\n",
                      encoding="utf-8")
    html = report_pdf.build_html(source, compact=True)
    assert 'class="cover-end"' not in html
    assert "break-before: auto" in html
    assert 'class="cover-end"' in report_pdf.build_html(source)
