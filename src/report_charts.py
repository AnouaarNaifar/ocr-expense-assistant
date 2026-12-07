"""Figures matplotlib du dashboard (étape 5) - partagées par l'app Streamlit ET l'export PDF.

Vocabulaire : CATÉGORIE = les 6 grandes catégories ; SOUS-CATÉGORIE = les 45 fines.
Une seule base de code pour l'affichage et le PDF : chaque fonction renvoie une Figure.
Palette et chrome repris du skill dataviz (instance de référence validée, surface claire) :
teintes catégorielles affectées aux catégories dans un ordre FIXE (la couleur suit la catégorie).
"""
import matplotlib

matplotlib.use("Agg")  # backend non interactif (headless + Streamlit + PDF)
import matplotlib.pyplot as plt

from reports import CATEGORIES_ORDRE

# Palette catégorielle validée (mode clair) - 8 slots, on en utilise 6 (un par catégorie).
_SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# Affectation FIXE catégorie -> couleur (même catégorie = même teinte partout, quel que soit son rang).
COULEUR_CATEGORIE = {c: _SERIES[i] for i, c in enumerate(CATEGORIES_ORDRE)}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def _tnd(v):
    """15799.3 -> '15 799 TND' (espace comme séparateur de milliers)."""
    return f"{v:,.0f} TND".replace(",", " ")


def _style(ax):
    """Axes discrets : pas de cadre haut/droite, baseline fine, ticks sans traits."""
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(BASELINE)
    ax.tick_params(length=0, labelsize=9)
    ax.title.set_color(INK)


def _barres_h(df, col_label, col_val, titre, couleurs, taille=(7, 4)):
    """Barres horizontales, plus grande en haut, avec valeur en bout de barre (label direct)."""
    fig, ax = plt.subplots(figsize=taille)
    labels = df[col_label].tolist()[::-1]           # plus grand en haut -> on inverse
    vals = df[col_val].tolist()[::-1]
    cols = couleurs[::-1]
    y = range(len(labels))
    ax.barh(list(y), vals, color=cols, height=0.68, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9, color=INK_2)
    vmax = max(vals) if vals else 1
    for yi, v in zip(y, vals):
        ax.text(v + vmax * 0.01, yi, _tnd(v), va="center", ha="left",
                fontsize=8.5, color=INK_2)
    ax.set_xlim(0, vmax * 1.18)
    ax.xaxis.set_visible(False)                     # labels directs -> axe x inutile
    ax.set_title(titre, fontsize=12, fontweight="bold", loc="left", pad=10)
    _style(ax)
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    return fig


def fig_par_mois(df_mois, taille=(7, 3.6)):
    """Évolution mensuelle de la dépense (série unique -> pas de légende, le titre nomme)."""
    fig, ax = plt.subplots(figsize=taille)
    x = range(len(df_mois))
    y = df_mois["montant"].tolist()
    ax.plot(list(x), y, color=_SERIES[0], linewidth=2, marker="o",
            markersize=5, markerfacecolor=_SERIES[0], markeredgecolor=SURFACE,
            markeredgewidth=1.2, zorder=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df_mois["mois"].tolist(), rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, (max(y) * 1.15) if y else 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.set_title("Dépense par mois (TND)", fontsize=12, fontweight="bold", loc="left", pad=10)
    _style(ax)
    fig.tight_layout()
    return fig


def fig_par_categorie(df_cat, taille=(7, 4)):
    """Dépense par catégorie - barres colorées par catégorie (identité = axe + couleur)."""
    couleurs = [COULEUR_CATEGORIE.get(c, _SERIES[7]) for c in df_cat["categorie"]]
    return _barres_h(df_cat, "categorie", "montant", "Dépense par catégorie (TND)", couleurs, taille)


def fig_par_sous_categorie(df_sc, taille=(7, 4.6)):
    """Top sous-catégories - barres colorées par CATÉGORIE parente + légende catégorie->couleur."""
    couleurs = [COULEUR_CATEGORIE.get(c, _SERIES[7]) for c in df_sc["categorie"]]
    fig = _barres_h(df_sc, "sous_categorie", "montant", "Top sous-catégories (TND)", couleurs, taille)
    ax = fig.axes[0]
    cats_presentes = [c for c in CATEGORIES_ORDRE if c in set(df_sc["categorie"])]
    poignees = [plt.Line2D([0], [0], marker="s", linestyle="",
                           markerfacecolor=COULEUR_CATEGORIE[c], markeredgecolor=SURFACE,
                           markersize=9, label=c) for c in cats_presentes]
    if poignees:
        ax.legend(handles=poignees, loc="lower right", frameon=False,
                  fontsize=8, labelcolor=INK_2, title="Catégorie", title_fontsize=8)
    fig.tight_layout()
    return fig


def fig_top_articles(df_art, taille=(7, 4.6)):
    """Top articles - série unique (une seule teinte, pas de légende)."""
    couleurs = [_SERIES[0]] * len(df_art)
    return _barres_h(df_art, "article", "montant", "Top articles (TND)", couleurs, taille)
