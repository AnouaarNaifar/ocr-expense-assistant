"""Agrégations pour le dashboard de dépenses (étape 5), pures pandas (sans matplotlib).

Vocabulaire d'affichage :
  - CATÉGORIE      = les 6 grandes catégories de la taxonomie (champ `categorie.groupe` en base)
  - SOUS-CATÉGORIE = les 45 catégories fines            (champ `categorie.nom` en base)

Lit la base unifiée `data/expenses.db` (tous les tickets = un seul jeu ; montants en
MILLIMES TND -> convertis ici en TND flottant). Fournit :
  - charger(db)                : DataFrame « plat » (1 ligne = 1 article + son ticket)
  - options(df)                : bornes de dates, catégories, sous-catégories (pour les filtres)
  - filtrer(df, ...)           : applique les filtres utilisateur (dates / catégories / sous-cat.)
  - kpis / par_mois / par_categorie / par_sous_categorie / top_articles / qualite
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "expenses.db"
MILLIME = 1000  # 1 TND = 1000 millimes (unité de stockage)

# Ordre FIXE des catégories (6) -> la couleur suit la catégorie, jamais son rang (règle dataviz).
CATEGORIES_ORDRE = ["Alimentation", "Maison", "Transport", "Santé", "Loisirs", "Vêtements & divers"]


def charger(db_path: Path = DB_PATH) -> pd.DataFrame:
    """DataFrame plat : 1 ligne = 1 article, avec le contexte de son ticket.

    Colonnes : ticket_id, ref, date (datetime), mois (str YYYY-MM), categorie, sous_categorie,
    article, quantite, prix (TND), cat_source, devise_origine, anomalie_ligne, anomalie_ticket.
    """
    con = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT  li.ticket_id,
                    t.ref,
                    t.date,
                    t.devise_origine,
                    c.groupe        AS categorie,
                    c.nom           AS sous_categorie,
                    li.nom          AS article,
                    li.quantite,
                    li.prix         AS prix_millimes,
                    li.cat_source,
                    li.anomalie     AS anomalie_ligne,
                    t.anomalie      AS anomalie_ticket
            FROM line_item li
            JOIN ticket    t ON li.ticket_id = t.id
            JOIN categorie c ON li.categorie_id = c.id
            """,
            con,
        )
    finally:
        con.close()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["mois"] = df["date"].dt.to_period("M")
    df["prix"] = df["prix_millimes"].fillna(0) / MILLIME     # millimes -> TND
    return df


def options(df: pd.DataFrame) -> dict:
    """Valeurs disponibles pour peupler les filtres de l'app."""
    categories = [c for c in CATEGORIES_ORDRE if c in set(df["categorie"])]
    sous_par_categorie = {
        c: sorted(df.loc[df["categorie"] == c, "sous_categorie"].dropna().unique().tolist())
        for c in categories
    }
    dates = df["date"].dropna()
    return {
        "date_min": dates.min().date() if not dates.empty else None,
        "date_max": dates.max().date() if not dates.empty else None,
        "categories": categories,
        "sous_par_categorie": sous_par_categorie,
    }


def filtrer(df, date_debut=None, date_fin=None, categories=None, sous_categories=None):
    """Applique les filtres utilisateur. Un filtre None/vide = « tout »."""
    m = pd.Series(True, index=df.index)
    if date_debut is not None:
        m &= df["date"] >= pd.Timestamp(date_debut)
    if date_fin is not None:
        m &= df["date"] <= pd.Timestamp(date_fin)
    if categories:
        m &= df["categorie"].isin(categories)
    if sous_categories:
        m &= df["sous_categorie"].isin(sous_categories)
    return df[m].copy()


# --------------------------------------------------------------------------- #
# Agrégations (chaque fonction prend le DataFrame DÉJÀ filtré)
# --------------------------------------------------------------------------- #
def kpis(df) -> dict:
    """Indicateurs d'en-tête : dépense totale, nb tickets, nb articles, panier moyen."""
    n_tickets = df["ticket_id"].nunique()
    total = float(df["prix"].sum())
    return {
        "total": total,                                   # TND
        "n_tickets": int(n_tickets),
        "n_articles": int(len(df)),
        "panier_moyen": total / n_tickets if n_tickets else 0.0,
    }


def par_mois(df) -> pd.DataFrame:
    """Dépense totale par mois (chronologique, mois vides inclus à 0)."""
    if df.empty:
        return pd.DataFrame(columns=["mois", "montant"])
    s = df.groupby("mois")["prix"].sum()
    plage = pd.period_range(df["mois"].min(), df["mois"].max(), freq="M")
    s = s.reindex(plage, fill_value=0.0)
    return pd.DataFrame({"mois": s.index.astype(str), "montant": s.values})


def par_categorie(df) -> pd.DataFrame:
    """Dépense par catégorie (6), triée par montant décroissant."""
    s = df.groupby("categorie")["prix"].sum().sort_values(ascending=False)
    return pd.DataFrame({"categorie": s.index, "montant": s.values})


def par_sous_categorie(df, n=10) -> pd.DataFrame:
    """Top n sous-catégories par dépense (avec la catégorie parente pour la couleur)."""
    g = df.groupby(["sous_categorie", "categorie"])["prix"].sum().sort_values(ascending=False)
    g = g.head(n).reset_index()
    return g.rename(columns={"prix": "montant"})


def top_articles(df, n=10) -> pd.DataFrame:
    """Top n articles par dépense cumulée."""
    s = df.groupby("article")["prix"].sum().sort_values(ascending=False).head(n)
    return pd.DataFrame({"article": s.index, "montant": s.values})


def qualite(df) -> dict:
    """Résumé qualité des données filtrées (exploite les drapeaux `anomalie`)."""
    from collections import Counter
    c = Counter()
    for a in df["anomalie_ligne"].dropna():
        for f in str(a).split(";"):
            if f:
                c[f] += 1
    tickets_incoherents = df.loc[
        df["anomalie_ticket"].fillna("").str.contains("total_incoherent"), "ticket_id"
    ].nunique()
    return {
        "drapeaux_lignes": dict(c),
        "lignes_marquees": int(df["anomalie_ligne"].notna().sum()),
        "tickets_total_incoherent": int(tickets_incoherents),
        "part_classifiee": float((df["cat_source"] == "classifiee").mean()) if len(df) else 0.0,
    }


if __name__ == "__main__":
    df = charger()
    print(f"articles chargés : {len(df)}  | tickets : {df['ticket_id'].nunique()}")
    print("options :", {k: v for k, v in options(df).items() if k != "sous_par_categorie"})
    print("KPIs (tout) :", kpis(df))
    print("\npar catégorie :\n", par_categorie(df).to_string(index=False))
    print("\nqualité :", qualite(df))
