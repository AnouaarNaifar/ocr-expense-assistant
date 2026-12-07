"""Création du schéma SQLite de l'assistant de dépenses (étape 4).

Deux tables : `ticket` (1) ──< `line_item` (N).
Montants stockés en **entiers** (plus petite unité monétaire, p.ex. millimes) pour éviter
les erreurs de virgule flottante. Provenance étiquetée (`source`, `date_source`, `cat_source`)
conformément aux règles d'enrichissement du projet.

La base (`data/expenses.db`) est régénérable → non versionnée (`*.db` dans .gitignore) ;
on versionne ce script.

Usage :
    python src/db.py                 # crée data/expenses.db (erreur si déjà présente)
    python src/db.py --reset         # recrée depuis zéro (DROP + CREATE)
    python src/db.py --path autre.db # chemin personnalisé
"""
import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "expenses.db"

SCHEMA = """
PRAGMA foreign_keys = ON;

-- L'utilisateur (profil de dépense). Un seul pour la démo : « père de famille ».
CREATE TABLE IF NOT EXISTS user (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    nom    TEXT NOT NULL,
    profil TEXT                            -- ex: 'père de famille'
);

-- Vocabulaire contrôlé des catégories de dépense (taxonomie).
CREATE TABLE IF NOT EXISTS categorie (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    nom        TEXT NOT NULL UNIQUE,       -- fin : 'viande et poisson', 'boulangerie'...
    groupe     TEXT,                       -- catégorie (6) : 'Alimentation','Transport'...
    definition TEXT                        -- description (désambiguïsation + guide classifieur)
);

-- Un ticket / une transaction (un reçu).
CREATE TABLE IF NOT EXISTS ticket (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER REFERENCES user(id),
    source       TEXT    NOT NULL,          -- lot d'origine : 'courses' | 'receipts_eval' | ...
    ref          TEXT,                      -- id d'origine (ex: 'synth_000', 'receipt_042')
    magasin      TEXT,                      -- commerçant (NULL pour CORD)
    date         TEXT,                      -- ISO 'YYYY-MM-DD'
    date_source  TEXT    CHECK (date_source IN ('reelle', 'synthetique')),
    devise         TEXT  DEFAULT 'TND',     -- devise de stockage : TOUJOURS 'TND' (base normalisée)
    devise_origine TEXT,                    -- devise d'origine (traçabilité) : 'IDR','EUR',...
    total          INTEGER,                 -- montant total en MILLIMES TND (entier)
    subtotal       INTEGER,                 -- sous-total avant taxe en millimes TND (nullable)
    tax            INTEGER,                  -- taxe en millimes TND
    anomalie       TEXT                      -- drapeaux de cohérence (cleaning.py), NULL si OK
);

-- Les articles d'un ticket (relation 1-à-N), catégorisés via la taxonomie.
CREATE TABLE IF NOT EXISTS line_item (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     INTEGER NOT NULL REFERENCES ticket(id) ON DELETE CASCADE,
    nom           TEXT,
    quantite      REAL,
    prix          INTEGER,                  -- prix total de la ligne en MILLIMES TND - champ clé
    prix_unitaire INTEGER,                  -- prix unitaire en millimes TND
    categorie_id  INTEGER REFERENCES categorie(id),
    cat_source    TEXT    CHECK (cat_source IN ('synthetique', 'classifiee')),
    anomalie      TEXT                      -- drapeaux dérivation/validation (cleaning.py), NULL si propre
);

-- Index utiles pour les rapports (agrégations par date / catégorie / utilisateur).
CREATE INDEX IF NOT EXISTS idx_ticket_date     ON ticket(date);
CREATE INDEX IF NOT EXISTS idx_ticket_source   ON ticket(source);
CREATE INDEX IF NOT EXISTS idx_ticket_user     ON ticket(user_id);
CREATE INDEX IF NOT EXISTS idx_item_ticket     ON line_item(ticket_id);
CREATE INDEX IF NOT EXISTS idx_item_categorie  ON line_item(categorie_id);
"""


def create_db(path: Path = DB_PATH, reset: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if reset and path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        con.commit()
    finally:
        con.close()
    return path


def _tables(path: Path):
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        info = {}
        for (t,) in rows:
            cols = con.execute(f"PRAGMA table_info({t})").fetchall()
            info[t] = [(c[1], c[2]) for c in cols]  # (nom, type)
        return info
    finally:
        con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crée le schéma SQLite de l'assistant de dépenses.")
    ap.add_argument("--path", default=str(DB_PATH), help="chemin de la base")
    ap.add_argument("--reset", action="store_true", help="recrée depuis zéro (DROP + CREATE)")
    args = ap.parse_args()

    p = create_db(Path(args.path), reset=args.reset)
    print(f"Base créée : {p}")
    for table, cols in _tables(p).items():
        print(f"\n[{table}]")
        for nom, typ in cols:
            print(f"  {nom:<14} {typ}")
