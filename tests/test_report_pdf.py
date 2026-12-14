"""Tests de la mise en page du rapport PDF (sans navigateur)."""
from src.reporting import report_pdf


def test_lists_glued_to_a_paragraph_are_separated():
    text = "Intro :\n1. un\n2. deux\n\n```\nx :\n- pas une liste\n```"
    out = report_pdf.add_blank_lines_before_lists(text)
    assert out.startswith("Intro :\n\n1. un\n2. deux")
    assert "x :\n- pas une liste" in out  # rien ne change dans un bloc de code


def test_html_has_cover_page_figures_and_breakable_hashes():
    html = report_pdf.build_html(report_pdf.REPORT)
    assert 'class="cover-end"' in html
    assert "Mohammed AMEKSA" in html
    assert html.count("<img") == 8
    assert '<code class="long">d1513ec63b385506' in html
