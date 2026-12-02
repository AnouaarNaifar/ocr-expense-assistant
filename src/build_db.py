"""Reconstruction complète de la base (étape 4), reproductible et sans Ollama au build.

Lance : schéma (src/db.py) → seed taxonomie → seed utilisateur → (à venir) chargement tickets.
Le collaborateur régénère la base à l'identique avec :  python src/build_db.py

Tout provient de sources VERSIONNÉES (ce script + données du repo) → aucun binaire à versionner.
"""
import sqlite3
from pathlib import Path

from db import create_db, DB_PATH   # schéma (même dossier src/)

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Taxonomie des catégories (vocabulaire contrôlé, français)
# --------------------------------------------------------------------------- #
TAXONOMIE = {
    "Courses": ["épicerie", "produits laitiers", "fruits et légumes", "boulangerie",
                "produits frais", "viande et poisson", "boissons", "hygiène",
                "entretien", "snack"],
    "Vêtements": ["haut", "pantalon", "chemise", "robe", "veste", "sweat", "accessoire"],
    "Maison": ["décoration", "textile", "rangement"],
    "Transport": ["carburant", "transport en commun", "taxi"],
    "Santé": ["pharmacie", "médecin"],
    "Loisirs": ["restaurant", "café", "cinéma", "abonnement"],
    "Autre": ["autre"],   # fourre-tout : article sans classe claire
}

USER = {"nom": "Père de famille", "profil": "père de famille"}


def seed_categories(con):
    for groupe, noms in TAXONOMIE.items():
        for nom in noms:
            con.execute(
                "INSERT OR IGNORE INTO categorie (nom, groupe) VALUES (?, ?)",
                (nom, groupe),
            )


def seed_user(con):
    con.execute(
        "INSERT INTO user (nom, profil) VALUES (?, ?)",
        (USER["nom"], USER["profil"]),
    )


def build(path: Path = DB_PATH):
    create_db(path, reset=True)          # repart d'une base vide propre
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        seed_categories(con)
        seed_user(con)
        con.commit()
        nc = con.execute("SELECT COUNT(*) FROM categorie").fetchone()[0]
        nu = con.execute("SELECT COUNT(*) FROM user").fetchone()[0]
        print(f"Base reconstruite : {path}")
        print(f"  catégories : {nc}  |  utilisateurs : {nu}")
    finally:
        con.close()
    return path


if __name__ == "__main__":
    build()
