"""Export PDF du rapport de dépenses (étape 5).

Assemble, à partir du DataFrame DÉJÀ filtré, un PDF multi-pages :
  1. page de garde : titre, période, filtres actifs, KPIs, note qualité
  2..n : les mêmes figures que le dashboard (report_charts) — une base de code unique.

Renvoie des octets (bytes) -> directement branché sur st.download_button côté app.
"""
import io
from datetime import date

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import reports as R
import report_charts as C


def _fig_garde(df, filtres_texte):
    """Construit et renvoie la figure « page de garde » (titre + période + filtres + KPIs + qualité)."""
    k = R.kpis(df)
    q = R.qualite(df)
    dates = df["date"].dropna()
    periode = (f"{dates.min().date()}  →  {dates.max().date()}"
               if not dates.empty else "aucune donnée")

    fig = plt.figure(figsize=(8.27, 11.69))          # A4 portrait
    fig.patch.set_facecolor(C.SURFACE)

    fig.text(0.07, 0.93, "Rapport de dépenses", fontsize=26, fontweight="bold", color=C.INK)
    fig.text(0.07, 0.895, f"Période : {periode}", fontsize=12, color=C.INK_2)
    fig.text(0.07, 0.875, f"Généré le {date.today().isoformat()}  ·  montants en TND",
             fontsize=9, color=C.MUTED)

    # Filtres actifs
    fig.text(0.07, 0.83, "Filtres", fontsize=11, fontweight="bold", color=C.INK)
    fig.text(0.07, 0.808, filtres_texte or "Aucun (tous les tickets)", fontsize=9.5,
             color=C.INK_2, wrap=True)

    # KPIs : 4 tuiles
    tiles = [
        ("Dépense totale", C._tnd(k["total"])),
        ("Tickets", f"{k['n_tickets']}"),
        ("Articles", f"{k['n_articles']}"),
        ("Panier moyen", C._tnd(k["panier_moyen"])),
    ]
    x0, w, y = 0.07, 0.215, 0.70
    for i, (lab, val) in enumerate(tiles):
        x = x0 + i * w
        fig.patches.append(plt.Rectangle((x, y), w - 0.02, 0.09, transform=fig.transFigure,
                                         facecolor="#f2f1ec", edgecolor="none", zorder=0))
        fig.text(x + 0.015, y + 0.058, val, fontsize=15, fontweight="bold", color=C.INK)
        fig.text(x + 0.015, y + 0.022, lab, fontsize=9, color=C.INK_2)

    # Note qualité (provenance + anomalies)
    fig.text(0.07, 0.63, "Qualité & provenance des données", fontsize=11,
             fontweight="bold", color=C.INK)
    lignes = [
        f"• Catégories classifiées par le LLM : {q['part_classifiee']*100:.0f} % des articles "
        f"(le reste = vérité terrain).",
        f"• Lignes avec un drapeau de contrôle : {q['lignes_marquees']} / {len(df)}.",
        f"• Tickets au total incohérent : {q['tickets_total_incoherent']}.",
        "• Devises d'origine converties en TND (taux fixes) → comparaisons indicatives.",
    ]
    for j, t in enumerate(lignes):
        fig.text(0.075, 0.60 - j * 0.025, t, fontsize=9.5, color=C.INK_2)

    fig.text(0.07, 0.04, "Assistant de gestion des dépenses — OCR + LLM + IA générative",
             fontsize=8, color=C.MUTED)
    return fig


def construire_pdf(df, filtres_texte="") -> bytes:
    """Construit le PDF complet (page de garde + graphiques) et renvoie les octets."""
    buf = io.BytesIO()
    with PdfPages(buf) as pp:
        garde = _fig_garde(df, filtres_texte)
        pp.savefig(garde)
        plt.close(garde)
        for fig in (
            C.fig_par_mois(R.par_mois(df), taille=(10, 5)),
            C.fig_par_categorie(R.par_categorie(df), taille=(10, 5)),
            C.fig_par_sous_categorie(R.par_sous_categorie(df, 12), taille=(10, 6)),
            C.fig_top_articles(R.top_articles(df, 12), taille=(10, 6)),
        ):
            pp.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    df = R.charger()
    data = construire_pdf(df, "Démo : tous les tickets")
    out = R.ROOT / "data" / "rapport_demo.pdf"
    out.write_bytes(data)
    print(f"PDF écrit : {out}  ({len(data)//1024} Ko)")
