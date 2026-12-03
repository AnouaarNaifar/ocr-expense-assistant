"""Reconstruction complète de la base (étape 4), reproductible et sans Ollama au build.

Schéma (src/db.py) → seed taxonomie → seed utilisateur → chargement du dataset unifié.
Le collaborateur régénère la base à l'identique avec :  python src/build_db.py

Tout provient de sources VERSIONNÉES :
  data/taxonomie.json          (vocabulaire + définitions)
  data/tickets/ground_truth.json  (160 tickets unifiés, catégories baked par article)
"""
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

from db import create_db, DB_PATH   # schéma (même dossier src/)

ROOT = Path(__file__).resolve().parents[1]
TAXONOMIE = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))
TICKETS_GT = ROOT / "data" / "tickets" / "ground_truth.json"
USER = {"nom": "Père de famille", "profil": "père de famille"}


# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #
def to_int(s):
    """Montant -> entier (plus petite unité). '44,000'->44000, '80.90'->8090."""
    if s is None:
        return None
    d = re.sub(r"\D", "", str(s))
    return int(d) if d else None


def to_qty(s):
    """Quantité -> float. '2.000'->2.0, '1'->1.0."""
    if s is None:
        return None
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return None


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return s.lower().strip()


# --------------------------------------------------------------------------- #
# Seeds
# --------------------------------------------------------------------------- #
def seed_categories(con):
    # TAXONOMIE = { groupe : { nom : définition } }
    for groupe, cats in TAXONOMIE.items():
        for nom, definition in cats.items():
            con.execute(
                "INSERT OR IGNORE INTO categorie (nom, groupe, definition) VALUES (?, ?, ?)",
                (nom, groupe, definition),
            )


def seed_user(con):
    return con.execute(
        "INSERT INTO user (nom, profil) VALUES (?, ?)", (USER["nom"], USER["profil"])
    ).lastrowid


def _cat_lookup(con):
    return {_norm(nom): cid for cid, nom in con.execute("SELECT id, nom FROM categorie")}


def load_tickets(con, user_id):
    """Charge le dataset unifié data/tickets/ (catégories déjà baked par article)."""
    cats = _cat_lookup(con)
    autre = cats.get("autre")
    data = json.loads(TICKETS_GT.read_text(encoding="utf-8"))
    nt = ni = 0
    for e in data:
        gt = e.get("gt_parse", {})
        sub = gt.get("sub_total", {}) or {}
        tot = gt.get("total", {}) or {}
        cur = con.execute(
            """INSERT INTO ticket (user_id, source, ref, magasin, date, date_source,
                                   devise, total, subtotal, tax)
               VALUES (?, ?, ?, ?, ?, 'synthetique', ?, ?, ?, ?)""",
            (user_id, e.get("source"), e.get("id"), e.get("magasin"), e.get("date"),
             e.get("devise"), to_int(tot.get("total_price")),
             to_int(sub.get("subtotal_price")), to_int(sub.get("tax_price"))),
        )
        tid = cur.lastrowid
        nt += 1
        menu = gt.get("menu", [])
        if isinstance(menu, dict):
            menu = [menu]
        for it in menu:
            cid = cats.get(_norm(it.get("sous_categorie")), autre)
            con.execute(
                """INSERT INTO line_item (ticket_id, nom, quantite, prix, prix_unitaire,
                                          categorie_id, cat_source)
                   VALUES (?, ?, ?, ?, ?, ?, 'synthetique')""",
                (tid, it.get("nm"), to_qty(it.get("cnt")), to_int(it.get("price")),
                 to_int(it.get("unitprice")), cid),
            )
            ni += 1
    return nt, ni


def build(path: Path = DB_PATH):
    create_db(path, reset=True)
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        seed_categories(con)
        uid = seed_user(con)
        nt, ni = load_tickets(con, uid)
        con.commit()
        nc = con.execute("SELECT COUNT(*) FROM categorie").fetchone()[0]
        print(f"Base reconstruite : {path}")
        print(f"  catégories : {nc}  |  utilisateur : 1")
        print(f"  tickets : {nt}  |  articles : {ni}")
    finally:
        con.close()
    return path


if __name__ == "__main__":
    build()
