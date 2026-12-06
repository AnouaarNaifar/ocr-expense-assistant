"""Convertit un fichier Markdown en PDF via Chrome headless (seul outil dispo localement).

Chaîne : Markdown -> HTML stylé (avec rendu mermaid) -> Chrome `--print-to-pdf`.
Les diagrammes ```mermaid``` sont rendus par mermaid.js (Chrome exécute le JS ; CDN requis).

Usage :
    python scripts/md_to_pdf.py docs/rapport_validation.md docs/rapport_validation.pdf
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

CHROME_CANDIDATS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 15mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
       font-size: 10.5pt; line-height: 1.38; color: #141414; }
h1 { font-size: 20pt; margin: 0 0 4pt; color: #0b0b0b; }
h2 { font-size: 14pt; margin: 13pt 0 5pt; padding-top: 5pt;
     border-top: 1px solid #e1e0d9; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 9pt 0 3pt; color: #222; page-break-after: avoid; }
p { margin: 4pt 0; }
p, li { color: #1c1c1c; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #f2f1ec; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f5f1; border: 1px solid #e1e0d9; border-radius: 6px;
      padding: 8px; overflow-x: auto; page-break-inside: avoid; font-size: 9pt; }
pre code { background: none; padding: 0; }
pre.mermaid { background: none; border: none; text-align: center; }
pre.mermaid svg { max-height: 230px; height: auto; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 9.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #d8d7d0; padding: 4px 7px; text-align: left; }
th { background: #f2f1ec; }
hr { border: none; border-top: 1px solid #e1e0d9; margin: 10pt 0; }
blockquote { margin: 6pt 0; padding: 5pt 11pt; border-left: 3px solid #2a78d6;
             background: #f5f8fe; color: #333; }
strong { color: #0b0b0b; }
"""

HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><style>{css}</style>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>mermaid.initialize({{ startOnLoad: true, theme: 'neutral' }});</script>
</head><body>{body}</body></html>"""


def _trouver_chrome():
    for c in CHROME_CANDIDATS:
        if Path(c).exists():
            return c
    raise FileNotFoundError("Chrome introuvable. Chemins testés : " + " ; ".join(CHROME_CANDIDATS))


def md_vers_html(md_text: str) -> str:
    """Convertit le Markdown en HTML, en préservant les blocs mermaid (source brute)."""
    diagrammes = []

    def _capter(m):
        diagrammes.append(m.group(1))
        return f"@@MERMAID{len(diagrammes) - 1}@@"

    # Isole ```mermaid ... ``` AVANT la conversion (sinon markdown les échappe).
    md_text = re.sub(r"```mermaid\n(.*?)```", _capter, md_text, flags=re.S)

    corps = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists", "toc"]
    )

    # Réinjecte chaque diagramme comme <pre class="mermaid"> (source non échappée).
    for i, d in enumerate(diagrammes):
        corps = corps.replace(f"<p>@@MERMAID{i}@@</p>",
                              f'<pre class="mermaid">\n{d}</pre>')
        corps = corps.replace(f"@@MERMAID{i}@@", f'<pre class="mermaid">\n{d}</pre>')
    return HTML.format(css=CSS, body=corps)


def convertir(md_path: Path, pdf_path: Path, budget_ms: int = 10000):
    html = md_vers_html(md_path.read_text(encoding="utf-8"))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_path.resolve()   # Chrome exige un chemin ABSOLU (son cwd != projet)

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = Path(f.name)

    chrome = _trouver_chrome()
    # --user-data-dir isolé : sinon, si Chrome tourne déjà, l'appel se rattache à
    # l'instance existante et n'écrit AUCUN PDF (piège classique sous Windows).
    profil = Path(tempfile.mkdtemp(prefix="chrome_pdf_"))
    cmd = [
        chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        f"--user-data-dir={profil}",
        "--run-all-compositor-stages-before-draw",
        f"--virtual-time-budget={budget_ms}",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    html_path.unlink(missing_ok=True)
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            "Chrome n'a pas produit de PDF.\n"
            f"return code: {r.returncode}\nstderr:\n{r.stderr[-1500:]}"
        )
    return pdf_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage : python scripts/md_to_pdf.py <entree.md> <sortie.pdf>")
        sys.exit(1)
    out = convertir(Path(sys.argv[1]), Path(sys.argv[2]))
    ko = out.stat().st_size // 1024 if out.exists() else 0
    print(f"PDF généré : {out}  ({ko} Ko)")
