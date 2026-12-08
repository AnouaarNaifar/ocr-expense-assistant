"""Q&A en langage naturel sur les dépenses - RAG + text-to-SQL (étape 5).

Pipeline (concepts du cours entre crochets) :
  question (FR)
   -> RÉCUPÉRATION  : sous-catégories sémantiquement proches (embeddings + repli TF-IDF)
                      + schéma de la base          [RAG / embeddings - NLP Ch2, IA Gen Ch3]
   -> GÉNÉRATION    : qwen3 produit une requête SQL SELECT (few-shot)   [prompt engineering]
   -> GARDE-FOU     : on n'exécute QUE du SELECT, en lecture seule      [limites/sûreté LLM]
   -> EXÉCUTION     : pandas.read_sql sur une connexion read-only
   -> RÉPONSE       : qwen3 reformule le résultat en langage naturel    [génération]

Nécessite Ollama (qwen3) pour la génération. Les embeddings utilisent un modèle Ollama
d'embeddings s'il est présent (`ollama pull nomic-embed-text`), sinon repli TF-IDF (sklearn).
Montants en base = MILLIMES TND (diviser par 1000 pour des TND).
"""
import json
import os
import re
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import reports as R  # DB_PATH

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
LLM = os.getenv("OLLAMA_MODEL", "qwen3")
TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))

_EMBED_CANDIDATS = ["nomic-embed-text", "mxbai-embed-large", "all-minilm"]

# Schéma présenté au modèle : montants en millimes TND, vocabulaire catégorie/sous-catégorie.
SCHEMA = """Base SQLite d'un assistant de dépenses. Tables et colonnes :

ticket(id, source, ref, magasin, date TEXT 'YYYY-MM-DD', devise, devise_origine,
       total, subtotal, tax)
   -- un reçu. total/subtotal/tax en MILLIMES TND (diviser par 1000.0 pour des TND).
line_item(id, ticket_id -> ticket.id, nom, quantite, prix, prix_unitaire,
          categorie_id -> categorie.id, cat_source)
   -- un article. prix = prix de la ligne en MILLIMES TND (diviser par 1000.0).
categorie(id, nom, groupe, definition)
   -- nom   = SOUS-CATÉGORIE fine (45 ; ex. 'boissons', 'carburant')
   -- groupe = CATÉGORIE (6 ; ex. 'Alimentation', 'Transport', 'Loisirs', 'Santé',
   --          'Maison', 'Vêtements & divers')

Règles : la « dépense » se calcule sur line_item.prix (÷1000.0 pour TND). Pour filtrer par
catégorie, joindre line_item -> categorie et filtrer sur categorie.groupe (catégorie) ou
categorie.nom (sous-catégorie). Pour filtrer par date, joindre line_item -> ticket."""

_FEWSHOT = """Exemples (question -> SQL SQLite, une seule requête SELECT) :

Q: Combien j'ai dépensé en Alimentation ?
SQL: SELECT SUM(li.prix)/1000.0 AS total_tnd FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.groupe='Alimentation';

Q: Mes 5 plus grosses dépenses par article ?
SQL: SELECT li.nom, SUM(li.prix)/1000.0 AS tnd FROM line_item li GROUP BY li.nom ORDER BY tnd DESC LIMIT 5;

Q: Combien de tickets en 2026 ?
SQL: SELECT COUNT(*) AS n FROM ticket WHERE date >= '2026-01-01' AND date <= '2026-12-31';

Q: Dépense par catégorie, de la plus grosse à la plus petite ?
SQL: SELECT c.groupe AS categorie, SUM(li.prix)/1000.0 AS tnd FROM line_item li JOIN categorie c ON li.categorie_id=c.id GROUP BY c.groupe ORDER BY tnd DESC;
"""


# --------------------------------------------------------------------------- #
# RÉCUPÉRATION - sous-catégories pertinentes (embeddings, repli TF-IDF)
# --------------------------------------------------------------------------- #
def _entrees_taxo():
    """Liste (sous_categorie, categorie, texte) pour tout le vocabulaire."""
    out = []
    for grp, cats in TAXO.items():
        for nom, d in cats.items():
            out.append((nom, grp, f"{nom} ({grp}) : {d}"))
    return out


def _embeddings(textes):
    """Embeddings via un modèle Ollama (1er dispo). Lève si aucun / Ollama injoignable."""
    import ollama
    for m in _EMBED_CANDIDATS:
        try:
            r = ollama.embed(model=m, input=textes)
            return r["embeddings"], f"embeddings:{m}"
        except Exception:
            continue
    raise RuntimeError("aucun modèle d'embeddings Ollama disponible")


def _sims_embeddings(question, textes):
    """Similarités cosinus question<->textes via embeddings Ollama. Lève si indisponible."""
    import numpy as np
    vecs, methode = _embeddings([question] + textes)
    M = np.array(vecs, dtype=float)
    q, D = M[0], M[1:]
    return D @ q / ((np.linalg.norm(D, axis=1) * np.linalg.norm(q)) + 1e-9), methode


def _sims_tfidf(question, textes):
    """Similarités cosinus via TF-IDF (sklearn) - repli sans modèle d'embeddings."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    V = TfidfVectorizer().fit([question] + textes)
    return cosine_similarity(V.transform([question]), V.transform(textes))[0], "tfidf"


def categories_pertinentes(question, k=8, methode="auto"):
    """Top-k sous-catégories sémantiquement proches de la question (RAG).

    `methode` : 'auto' (embeddings sinon repli TF-IDF), 'embeddings' (force) ou 'tfidf' (force).
    Retourne (liste[(sous_categorie, categorie)], methode_utilisée).
    """
    import numpy as np
    entrees = _entrees_taxo()
    textes = [e[2] for e in entrees]
    if methode == "tfidf":
        sims, m = _sims_tfidf(question, textes)
    elif methode == "embeddings":
        sims, m = _sims_embeddings(question, textes)
    else:
        try:
            sims, m = _sims_embeddings(question, textes)
        except Exception:
            sims, m = _sims_tfidf(question, textes)
    idx = np.argsort(sims)[::-1][:k]
    return [(entrees[i][0], entrees[i][1]) for i in idx], m


# --------------------------------------------------------------------------- #
# GÉNÉRATION SQL + GARDE-FOU + EXÉCUTION
# --------------------------------------------------------------------------- #
_INTERDITS = ["insert", "update", "delete", "drop", "alter", "create", "attach",
              "detach", "pragma", "replace", "truncate", "vacuum", "reindex"]


def sql_lecture_seule(sql: str) -> bool:
    """True si `sql` est UNE seule requête SELECT/WITH sans mot-clé d'écriture."""
    s = sql.strip().rstrip(";").strip()
    if not s or ";" in s:                      # une seule instruction
        return False
    low = s.lower()
    if not (low.startswith("select") or low.startswith("with")):
        return False
    return not any(re.search(rf"\b{k}\b", low) for k in _INTERDITS)


def _extraire_sql(txt: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    txt = txt.replace("```sql", "```")
    m = re.search(r"```(.*?)```", txt, flags=re.S)
    if m:
        txt = m.group(1)
    m = re.search(r"(?is)\b(select|with)\b.*", txt)
    return (m.group(0).strip().rstrip(";") if m else txt.strip().rstrip(";"))


def generer_sql(question, cats_pertinentes):
    """qwen3 -> requête SQL SELECT (SQLite), guidée par le schéma + catégories récupérées."""
    import ollama
    contexte = ", ".join(f"{sc} ({cat})" for sc, cat in cats_pertinentes)
    prompt = (
        f"{SCHEMA}\n\n{_FEWSHOT}\n"
        f"Catégories possiblement pertinentes pour la question : {contexte}\n\n"
        f"Question : {question}\n"
        "Génère UNE seule requête SQLite SELECT qui répond à la question. "
        "Réponds uniquement par la requête SQL, sans explication."
    )
    r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                    think=False, options={"temperature": 0, "num_predict": 300})
    return _extraire_sql(r["message"]["content"])


def executer(sql, db_path=None, limit=1000):
    """Exécute `sql` sur une connexion SQLite READ-ONLY. Retourne un DataFrame (tronqué)."""
    db_path = db_path or R.DB_PATH
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(sql, con).head(limit)
    finally:
        con.close()


def formuler_reponse(question, df):
    """qwen3 reformule le résultat (petit) en une réponse en langage naturel."""
    import ollama
    extrait = df.head(20).to_string(index=False)
    prompt = (
        "Tu es un assistant de dépenses. Réponds en français, en une ou deux phrases, à la "
        "question en t'appuyant UNIQUEMENT sur le résultat SQL fourni. Les montants sont en TND.\n\n"
        f"Question : {question}\n\nRésultat :\n{extrait}\n\nRéponse :"
    )
    r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                    think=False, options={"temperature": 0.2, "num_predict": 200})
    return re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip()


def repondre(question, db_path=None):
    """Pipeline complet. Retourne {question, methode_rag, categories, sql, erreur, resultat, reponse}."""
    cats, methode = categories_pertinentes(question)
    out = {"question": question, "methode_rag": methode, "categories": cats,
           "sql": None, "erreur": None, "resultat": None, "reponse": None}
    try:
        sql = generer_sql(question, cats)
        out["sql"] = sql
        if not sql_lecture_seule(sql):
            out["erreur"] = "Requête rejetée (non lecture seule)."
            return out
        df = executer(sql, db_path)
        out["resultat"] = df
        out["reponse"] = formuler_reponse(question, df)
    except Exception as e:
        out["erreur"] = str(e)
    return out


# --------------------------------------------------------------------------- #
# Auto-test des parties DÉTERMINISTES (sans LLM) + démo si Ollama dispo
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    # 1) Garde-fou lecture seule
    bons = ["SELECT 1", "select sum(prix) from line_item",
            "WITH t AS (SELECT 1) SELECT * FROM t"]
    mauvais = ["DROP TABLE ticket", "SELECT 1; DELETE FROM ticket",
               "update ticket set total=0", "INSERT INTO user VALUES (1)"]
    assert all(sql_lecture_seule(s) for s in bons), "garde-fou : faux négatif"
    assert not any(sql_lecture_seule(s) for s in mauvais), "garde-fou : faux positif"
    print("[ok] garde-fou lecture seule")

    # 2) Exécution read-only d'un SELECT canonique
    df = executer("SELECT c.groupe, SUM(li.prix)/1000.0 AS tnd FROM line_item li "
                  "JOIN categorie c ON li.categorie_id=c.id GROUP BY c.groupe ORDER BY tnd DESC")
    print("[ok] exécution read-only :\n", df.to_string(index=False))

    # 3) Récupération RAG (embeddings si Ollama, sinon repli TF-IDF)
    cats, methode = categories_pertinentes("combien pour la voiture et l'essence ?")
    print(f"[ok] récupération ({methode}) :", cats[:5])

    # 4) Démo complète si une question est passée en argument (nécessite Ollama)
    if len(sys.argv) > 1:
        res = repondre(" ".join(sys.argv[1:]))
        print("\nSQL   :", res["sql"])
        print("ERREUR:", res["erreur"])
        if res["resultat"] is not None:
            print("RESULT:\n", res["resultat"].to_string(index=False))
        print("REPONSE:", res["reponse"])
