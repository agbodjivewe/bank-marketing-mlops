"""Génère le rapport en PDF à partir de docs/rapport/rapport.md.

    python -m src.reporting.report_pdf
    python -m src.reporting.report_pdf --source docs/soutenance/fiche_membre1_wilfried.md --compact

Markdown → HTML mis en page pour l'impression (A4, numéros de page) → PDF avec le
navigateur Microsoft Edge (ou Chrome) en mode sans fenêtre. Aucune dépendance de plus :
la bibliothèque Markdown est déjà installée avec MLflow.
Résultat : docs/rapport/rapport.pdf (non versionné : *.pdf est dans .gitignore).
--compact : pas de page de titre ni de saut de page par section (fiches de soutenance).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT = REPO_ROOT / "docs" / "rapport" / "rapport.md"
BROWSERS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
)

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page) " / " counter(pages);
                         font: 9pt 'Segoe UI', sans-serif; color: #666; } }
@page :first { @bottom-center { content: none; } }
body { font: 10.5pt/1.5 'Segoe UI', 'Calibri', sans-serif; color: #1a1a1a; }
h1 { font-size: 22pt; color: #17607a; margin: 55mm 0 6mm; line-height: 1.25; }
h1 + p { font-size: 14pt; color: #555; margin-bottom: 12mm; }
h2 { font-size: 15pt; color: #17607a; border-bottom: 2px solid #17607a; padding-bottom: 2mm;
     break-before: page; margin-top: 0; }
h3 { font-size: 12pt; color: #17607a; margin-top: 6mm; break-after: avoid; }
h4 { font-size: 11pt; break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0 4mm; font-size: 9pt;
        break-inside: auto; }
tr { break-inside: avoid; }
th, td { border: 1px solid #c9d3d8; padding: 1.5mm 2mm; vertical-align: top; text-align: left; }
th { background: #e8f0f3; }
code { font: 8.8pt 'Cascadia Mono', 'Consolas', monospace; background: #f2f4f5;
       padding: 0 1px; border-radius: 2px; overflow-wrap: anywhere; }
code.long { word-break: break-all; }   /* empreintes, noms d'images */
pre { background: #f2f4f5; padding: 3mm; border-radius: 3px; font-size: 8pt;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; font-size: 8pt; }
img { max-width: 100%; max-height: 120mm; display: block; margin: 4mm auto 1mm;
      break-inside: avoid; }
p:has(> img) { break-after: avoid; text-align: center; }
p > em:only-child { display: block; text-align: center; font-size: 9pt; color: #444; }
hr { border: none; border-top: 1px solid #ddd; margin: 5mm 0; }
.cover-end { break-after: page; border: none; margin: 0; }
thead:has(th:empty:first-child + th:empty:last-child) { display: none; }
blockquote { border-left: 3px solid #17607a; margin: 3mm 0; padding: 0 4mm; color: #333; }
"""

# Fiches courtes : titre en haut de la première page, sections à la suite.
COMPACT_CSS = """
@page :first { @bottom-center { content: counter(page) " / " counter(pages);
                                font: 9pt 'Segoe UI', sans-serif; color: #666; } }
h1 { font-size: 18pt; margin: 0 0 2mm; }
h1 + p { font-size: 11pt; margin-bottom: 4mm; }
h2 { break-before: auto; margin-top: 7mm; break-after: avoid; }
"""


def find_browser() -> str:
    for path in BROWSERS:
        if Path(path).exists():
            return path
    for name in ("msedge", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("Navigateur introuvable : installez Microsoft Edge ou Google Chrome.")


LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s")


def add_blank_lines_before_lists(text: str) -> str:
    """GitHub accepte une liste collée au paragraphe précédent ; Python-Markdown non."""
    lines, out, in_code = text.splitlines(), [], False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if (not in_code and LIST_ITEM.match(line) and out and out[-1].strip()
                and not LIST_ITEM.match(out[-1]) and not out[-1].startswith((" ", "\t"))):
            out.append("")
        out.append(line)
    return "\n".join(out)


def build_html(source: Path, compact: bool = False) -> str:
    text = add_blank_lines_before_lists(source.read_text(encoding="utf-8"))
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    # La page de titre se termine au premier trait horizontal ; les autres traits
    # avant un titre de section sont inutiles (chaque section commence une page).
    # Seuls les codes longs (empreintes SHA-256…) peuvent être coupés n'importe où :
    # sinon le texte justifié s'étire sur la ligne précédente.
    body = re.sub(r"<code>([^<]{28,})</code>", r'<code class="long">\1</code>', body)
    if not compact:
        body = body.replace("<hr />", '<hr class="cover-end" />', 1)
    body = re.sub(r"<hr />\s*(?=<h2)", "", body)
    css = CSS + (COMPACT_CSS if compact else "")
    base = source.parent.resolve().as_uri() + "/"
    return (f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">'
            f'<base href="{base}"><title>Projet 4 — {source.stem}</title>'
            f"<style>{css}</style></head><body>{body}</body></html>")


def build_pdf(source: Path = REPORT, output: Path | None = None,
              compact: bool = False) -> Path:
    output = (output or source.with_suffix(".pdf")).resolve()
    output.unlink(missing_ok=True)
    # ignore_cleanup_errors : Edge peut garder un fichier de profil ouvert quelques instants.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        html = Path(tmp) / "rapport.html"
        html.write_text(build_html(source, compact), encoding="utf-8")
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu",
                        f"--user-data-dir={Path(tmp) / 'profile'}",  # Edge déjà ouvert : profil séparé
                        "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={output}", html.resolve().as_uri()],
                       check=True, capture_output=True, timeout=180)
        # Sous Windows, msedge.exe rend la main avant la fin de l'impression :
        # on attend que le PDF existe et que sa taille ne bouge plus.
        _wait_until_written(output, timeout=180)
    return output


def _wait_until_written(path: Path, timeout: float) -> None:
    deadline, last_size = time.monotonic() + timeout, -1
    while time.monotonic() < deadline:
        size = path.stat().st_size if path.exists() else -1
        if size > 0 and size == last_size:
            return
        last_size = size
        time.sleep(1)
    raise RuntimeError("Le navigateur n'a pas produit le PDF à temps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Génère un PDF à partir d'un fichier Markdown")
    parser.add_argument("--source", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    print(build_pdf(args.source, args.output, args.compact))
