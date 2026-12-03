"""Reconstruction complète de la base (étape 4), reproductible et sans Ollama au build.

Lance : schéma (src/db.py) → seed taxonomie → seed utilisateur → (à venir) chargement tickets.
Le collaborateur régénère la base à l'identique avec :  python src/build_db.py

Tout provient de sources VERSIONNÉES (ce script + données du repo) → aucun binaire à versionner.
"""
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

from db import create_db, DB_PATH   # schéma (même dossier src/)

ROOT = Path(__file__).resolve().parents[1]
SYNTH_DIR = ROOT / "synthetic_receipts"


# --------------------------------------------------------------------------- #
# Conversions (cohérentes avec le format des données)
# --------------------------------------------------------------------------- #
def to_int(s):
    """Montant -> entier (plus petite unité). '44,000'->44000, '60.000'->60000."""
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
    """Normalise pour le matching de catégorie (sans accents, minuscule)."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower().strip()

# --------------------------------------------------------------------------- #
# Taxonomie des catégories (vocabulaire contrôlé) — source unique versionnée.
# Lue depuis data/taxonomie.json pour être partagée par les autres briques
# (chargement, classification des articles CORD, etc.).
# --------------------------------------------------------------------------- #
TAXONOMIE_PATH = ROOT / "data" / "taxonomie.json"
TAXONOMIE = json.loads(TAXONOMIE_PATH.read_text(encoding="utf-8"))

USER = {"nom": "Père de famille", "profil": "père de famille"}

RECEIPTS_EVAL_DIR = ROOT / "data" / "receipts_eval"

# Domaine (meta.domain, vérité terrain par ticket) -> catégorie française de la taxonomie.
DOMAINE_FR = {
    "supermarket": "supermarché", "pharmacy": "pharmacie", "fuel": "carburant",
    "clothing": "vêtements", "cinema": "cinéma", "taxi": "taxi", "train": "train",
    "parking": "parking", "auto_repair": "garage", "electronics": "électronique",
    "hardware": "quincaillerie", "bookstore": "librairie", "hotel": "hôtel",
    "salon": "salon de beauté", "pet": "animalerie", "florist": "fleuriste",
    "sports": "sport", "telecom": "télécom", "home_decor": "décoration",
    "laundry": "pressing",
}


def seed_categories(con):
    # TAXONOMIE = { groupe : { nom : définition } }
    for groupe, cats in TAXONOMIE.items():
        for nom, definition in cats.items():
            con.execute(
                "INSERT OR IGNORE INTO categorie (nom, groupe, definition) VALUES (?, ?, ?)",
                (nom, groupe, definition),
            )


def seed_user(con):
    cur = con.execute(
        "INSERT INTO user (nom, profil) VALUES (?, ?)",
        (USER["nom"], USER["profil"]),
    )
    return cur.lastrowid


def _cat_lookup(con):
    """{nom normalisé -> id} pour retrouver une catégorie malgré les accents."""
    return {_norm(nom): cid for cid, nom in con.execute("SELECT id, nom FROM categorie")}


def load_synthetic(con, user_id):
    """Charge les 60 tickets synthétiques (données complètes + catégories vérité terrain)."""
    cats = _cat_lookup(con)
    autre = cats.get("autre")
    data = json.loads((SYNTH_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    n_tickets = n_items = 0
    for rec in data:
        gt = rec["ground_truth"]["gt_parse"]
        meta = rec["synthetic_meta"]
        cur = con.execute(
            """INSERT INTO ticket (user_id, source, ref, magasin, date, date_source,
                                   devise, total, subtotal, tax)
               VALUES (?, 'synthetique', ?, ?, ?, 'synthetique', ?, ?, NULL, NULL)""",
            (user_id, rec["image"], meta.get("magasin"), meta.get("date"),
             meta.get("devise", "TND"), to_int(gt["total"].get("total_price"))),
        )
        tid = cur.lastrowid
        n_tickets += 1
        # catégorie par nom d'article (vérité terrain synthétique)
        cat_par_nm = {c["nm"]: c["categorie"] for c in meta.get("categories", [])}
        for it in gt.get("menu", []):
            cat_label = cat_par_nm.get(it.get("nm"))
            cid = cats.get(_norm(cat_label), autre)
            con.execute(
                """INSERT INTO line_item (ticket_id, nom, quantite, prix, prix_unitaire,
                                          categorie_id, cat_source)
                   VALUES (?, ?, ?, ?, ?, ?, 'synthetique')""",
                (tid, it.get("nm"), to_qty(it.get("cnt")), to_int(it.get("price")),
                 to_int(it.get("unitprice")), cid),
            )
            n_items += 1
    return n_tickets, n_items


def load_receipts_eval(con, user_id):
    """Charge les 100 reçus multi-domaines (receipts_eval), format CORD gt_parse.

    Catégorie = `meta.domain` (vérité terrain par ticket) traduite en français, appliquée
    à chaque article. Devise ignorée (montants stockés en entier tel quel). Date = meta.datetime.
    """
    cats = _cat_lookup(con)
    autre = cats.get("autre")
    ann_dir = RECEIPTS_EVAL_DIR / "annotations"
    if not ann_dir.is_dir():
        return 0, 0
    n_tickets = n_items = 0
    for f in sorted(ann_dir.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        meta, gt = d.get("meta", {}), d.get("gt_parse", {})
        cid = cats.get(_norm(DOMAINE_FR.get(meta.get("domain"))), autre)
        sub = gt.get("sub_total", {}) or {}
        tot = gt.get("total", {}) or {}
        cur = con.execute(
            """INSERT INTO ticket (user_id, source, ref, magasin, date, date_source,
                                   devise, total, subtotal, tax)
               VALUES (?, 'synthetique', ?, ?, ?, 'synthetique', ?, ?, ?, ?)""",
            (user_id, "receipts_eval/" + f.stem, meta.get("store_name"),
             (meta.get("datetime") or "")[:10], meta.get("currency"),
             to_int(tot.get("total_price")), to_int(sub.get("subtotal_price")),
             to_int(sub.get("tax_price"))),
        )
        tid = cur.lastrowid
        n_tickets += 1
        menu = gt.get("menu", [])
        if isinstance(menu, dict):
            menu = [menu]
        for it in menu:
            con.execute(
                """INSERT INTO line_item (ticket_id, nom, quantite, prix, prix_unitaire,
                                          categorie_id, cat_source)
                   VALUES (?, ?, ?, ?, ?, ?, 'synthetique')""",
                (tid, it.get("nm"), to_qty(it.get("cnt")), to_int(it.get("price")),
                 to_int(it.get("unitprice")), cid),
            )
            n_items += 1
    return n_tickets, n_items


def build(path: Path = DB_PATH):
    create_db(path, reset=True)          # repart d'une base vide propre
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        seed_categories(con)
        uid = seed_user(con)
        nt, ni = load_synthetic(con, uid)
        nt2, ni2 = load_receipts_eval(con, uid)
        con.commit()
        nc = con.execute("SELECT COUNT(*) FROM categorie").fetchone()[0]
        print(f"Base reconstruite : {path}")
        print(f"  catégories : {nc}  |  utilisateur : 1")
        print(f"  tickets courses     : {nt}  |  articles : {ni}")
        print(f"  reçus multi-domaines: {nt2}  |  articles : {ni2}")
        print(f"  TOTAL tickets : {nt + nt2}  |  TOTAL articles : {ni + ni2}")
    finally:
        con.close()
    return path


if __name__ == "__main__":
    build()
