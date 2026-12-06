"""Ingestion d'un nouveau ticket (image) dans la base — pour le dashboard (étape 5).

image (PIL) ─► pipeline.process (OCR vision qwen2.5vl + extraction LLM qwen3)
            ─► classification des articles (LLM qwen3, par ticket pour le contexte)
            ─► insertion en base (mêmes règles cleaning + conversion TND que build_db.py)

⚠️ Nécessite Ollama lancé (`ollama serve`) + modèles `qwen2.5vl:7b` et `qwen3`.
Le ticket est marqué source='upload', cat_source='classifiee', date_source='reelle'.
"""
import json
import time
import unicodedata
from datetime import date as _date
from pathlib import Path

import sqlite3
from dotenv import load_dotenv

import reports as R
from cleaning import to_int, vers_tnd

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))
NOM_TO_GROUPE = {nom: grp for grp, cats in TAXO.items() for nom in cats}
NOMS = list(NOM_TO_GROUPE)
_LISTE = "\n".join(f"- {nom} ({grp}) : {d}"
                   for grp, cats in TAXO.items() for nom, d in cats.items())


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return s.lower().strip()


def _match(val):
    """Valeur LLM -> nom de sous-catégorie valide (exact puis souple), sinon 'autre'."""
    v = _norm(val)
    for nom in NOMS:
        if _norm(nom) == v:
            return nom
    for nom in NOMS:
        if _norm(nom) in v and v:
            return nom
    return "autre"


def _classer(noms, llm):
    """Classe tous les articles d'UN ticket en un appel (contexte -> moins de 'autre')."""
    import ollama
    import re
    liste = "\n".join(f"- {n}" for n in noms)
    prompt = (
        "Voici les articles d'UN SEUL ticket de caisse. Déduis le type de commerce, puis "
        "classe CHAQUE article dans une sous-catégorie de la liste.\n\n"
        f"Sous-catégories autorisées :\n{_LISTE}\n\n"
        "N'utilise \"autre\" QUE pour une ligne qui n'est pas un vrai produit (promo, total...).\n\n"
        f"Articles :\n{liste}\n\n"
        "Réponds UNIQUEMENT par un objet JSON {nom_article_exact: sous_catégorie}."
    )
    try:
        r = ollama.chat(model=llm, messages=[{"role": "user", "content": prompt}],
                        think=False, options={"temperature": 0, "num_predict": 600})
        txt = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S)
        a, b = txt.find("{"), txt.rfind("}")
        d = json.loads(txt[a:b + 1]) if a != -1 and b > a else {}
    except Exception:
        d = {}
    return {n: _match(d.get(n, "")) for n in noms}


def ajouter_ticket(image, devise="TND", date_ticket=None, magasin=None, db_path=R.DB_PATH):
    """Traite une image de ticket et l'insère en base. Retourne un résumé.

    `image` : PIL.Image. `devise` : devise d'origine (conversion -> TND). `date_ticket` : ISO.
    Lève une exception si Ollama/les modèles ne répondent pas (à gérer par l'appelant).
    """
    import os
    from pipeline import process
    from build_db import _inserer_menu

    llm = os.getenv("OLLAMA_MODEL", "qwen3")
    rec = process(image)                                   # OCR + extraction (LLM)
    menu = [it for it in rec.get("menu", []) if it.get("nm")]
    mapping = _classer([it["nm"] for it in menu], llm) if menu else {}
    for it in menu:
        it["sous_categorie"] = mapping.get(it["nm"], "autre")

    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        uid = con.execute("SELECT id FROM user LIMIT 1").fetchone()[0]
        cats = {_norm(n): cid for cid, n in con.execute("SELECT id, nom FROM categorie")}
        autre = cats.get("autre")
        cur = con.execute(
            """INSERT INTO ticket (user_id, source, ref, magasin, date, date_source,
                                   devise, devise_origine, total, subtotal, tax)
               VALUES (?, 'upload', ?, ?, ?, 'reelle', 'TND', ?, ?, ?, ?)""",
            (uid, f"upload_{int(time.time())}", magasin,
             (date_ticket or _date.today().isoformat()), devise,
             vers_tnd(to_int(rec.get("total_price")), devise),
             vers_tnd(to_int(rec.get("subtotal_price")), devise),
             vers_tnd(to_int(rec.get("tax_price")), devise)),
        )
        tid = cur.lastrowid
        n = _inserer_menu(con, tid, menu, cats, autre, "classifiee", devise)
        con.commit()
    finally:
        con.close()

    return {
        "ticket_id": tid,
        "articles": n,
        "total_tnd": (vers_tnd(to_int(rec.get("total_price")), devise) or 0) / 1000,
        "ocr_anomaly": rec.get("ocr_anomaly"),
    }
