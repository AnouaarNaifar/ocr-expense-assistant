"""Modèle B du classifieur : baseline LLM (qwen3), SANS entraînement.

Classe un nom d'article dans une sous-catégorie de la taxonomie, en donnant au
modèle la liste des catégories + leurs définitions (few-shot sémantique). À comparer
au modèle A (TF-IDF+LogReg) sur EXACTEMENT le même jeu de test à noms disjoints.

Usage (éval head-to-head A vs B) :
    python scripts/classify_llm.py            # split figé, ~25% test, noms disjoints
"""
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
import ollama

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
LLM = os.getenv("OLLAMA_MODEL", "qwen3")
sys.path.insert(0, str(ROOT / "src"))
from classifier import (charger_articles, construire_modele,  # noqa: E402
                        split_noms_disjoints, SOUS_TO_POSTE)

TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "classification"


def _catalogue(classes):
    """Liste 'nom : définition' des sous-catégories candidates (celles vues en données)."""
    lignes = []
    for grp, cats in TAXO.items():
        for nom, desc in cats.items():
            if nom in classes:
                lignes.append(f"- {nom} : {desc}")
    return "\n".join(lignes)


def classify_llm(nom, classes, catalogue):
    """Renvoie la sous-catégorie prédite (parmi `classes`) pour un nom d'article."""
    prompt = (
        "Tu classes un article de ticket de caisse dans UNE seule catégorie.\n"
        "Catégories possibles (nom : définition) :\n"
        f"{catalogue}\n\n"
        f'Article : "{nom}"\n'
        "Réponds UNIQUEMENT par un objet JSON {\"categorie\": \"<nom exact d\'une catégorie ci-dessus>\"}."
    )
    r = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format={"type": "object",
                "properties": {"categorie": {"type": "string", "enum": sorted(classes)}},
                "required": ["categorie"]},
        options={"temperature": 0, "num_predict": 50},
    )
    txt = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S)
    a, b = txt.find("{"), txt.rfind("}")
    try:
        pred = json.loads(txt[a:b + 1]).get("categorie")
    except (json.JSONDecodeError, ValueError):
        pred = None
    return pred if pred in classes else "autre"


def main():
    from sklearn.metrics import f1_score, accuracy_score
    import numpy as np

    X, ys, yp, meta = charger_articles(dedupe_courses=False)   # jeu unifié complet
    X = np.array(X); ys = np.array(ys)

    # Split FIGÉ à noms disjoints (le nom = groupe -> jamais train ET test) : A et B
    # sont jugés sur EXACTEMENT les mêmes articles de test.
    tr, te = split_noms_disjoints(X, ys)
    classes = sorted(set(ys))                    # espace d'étiquettes commun à A et B
    catalogue = _catalogue(classes)

    # Modèle A : entraîné sur train, prédit test
    A = construire_modele().fit(X[tr], ys[tr])
    predA = list(A.predict(X[te]))

    # Modèle B : LLM sur chaque article de test (0 entraînement)
    predB = []
    for n, i in enumerate(te, 1):
        predB.append(classify_llm(X[i], classes, catalogue))
        if n % 20 == 0:
            print(f"  LLM {n}/{len(te)}", flush=True)

    yte = list(ys[te])

    # Sauvegarde (le notebook 04 relit ce cache, pas besoin de relancer le LLM)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "head_to_head.json").write_text(json.dumps({
        "noms": [X[i] for i in te], "y_true": yte,
        "pred_A": predA, "pred_B": predB, "classes": classes,
        "n_train": len(tr), "n_test": len(te),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    def _poste(lst):
        return [SOUS_TO_POSTE.get(s, "Vêtements & divers") for s in lst]

    lignes = [f"=== Head-to-head A vs B (test noms disjoints, n={len(te)}) ==="]
    for tag, pred in [("A TF-IDF+LogReg", predA), ("B LLM qwen3", predB)]:
        pred = np.array(pred); yv = np.array(yte)
        lignes.append(f"{tag:<18} sous-cat: F1 macro={f1_score(yv,pred,average='macro',zero_division=0):.3f}  "
                      f"F1 pond={f1_score(yv,pred,average='weighted',zero_division=0):.3f}  acc={accuracy_score(yv,pred):.3f}")
        pp, ypp = np.array(_poste(pred)), np.array(_poste(yv))
        lignes.append(f"{'':<18} poste 6 : F1 macro={f1_score(ypp,pp,average='macro',zero_division=0):.3f}  acc={accuracy_score(ypp,pp):.3f}")
    print("\n".join(lignes))
    print("\ncache ->", OUT / "head_to_head.json")


if __name__ == "__main__":
    main()
