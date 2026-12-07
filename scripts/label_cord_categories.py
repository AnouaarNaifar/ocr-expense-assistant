"""Brouillon de vérité terrain « catégorie » pour CORD (à VALIDER à la main).

Pour chaque article des 100 tickets CORD (split test), propose une sous-catégorie (nom fin)
de la taxonomie via qwen3, et en déduit la catégorie (groupe). Sert d'évaluateur de la
classification - À CONDITION d'être validé par un humain OU comparé à un classifieur d'une
AUTRE méthode (sinon évaluation circulaire).

Sortie : data/eval/cord_categories_gt.jsonl  (1 ligne/ticket : index + menu[{nm,categorie,sous_categorie}])
Usage : python scripts/label_cord_categories.py
"""
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from datasets import load_dataset
import ollama

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
LLM = os.getenv("OLLAMA_MODEL", "qwen3")

TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))
NOM_TO_GROUPE = {nom: grp for grp, cats in TAXO.items() for nom in cats}
NOMS = list(NOM_TO_GROUPE)

# Liste des sous-catégories + définitions pour le prompt.
LISTE = "\n".join(f"- {nom} ({grp}) : {df}"
                  for grp, cats in TAXO.items() for nom, df in cats.items())


def _match(val):
    """Valeur LLM -> nom de sous-catégorie valide (match exact puis souple)."""
    val = str(val).strip().lower()
    for nom in NOMS:
        if nom.lower() == val:
            return nom
    for nom in NOMS:
        if nom.lower() in val:
            return nom
    return "autre"


def classify_ticket(noms):
    """Classe TOUS les articles d'un ticket en un seul appel, AVEC contexte.

    Le modèle voit la liste complète -> déduit le type de commerce (café, boulangerie…)
    -> bien moins de 'autre'. Retourne {nm: sous_catégorie}.
    """
    liste_articles = "\n".join(f"- {nm}" for nm in noms)
    prompt = (
        "Voici les articles d'UN SEUL ticket de caisse. Déduis le type de commerce, "
        "puis classe CHAQUE article dans une sous-catégorie de la liste ci-dessous.\n\n"
        f"Sous-catégories autorisées :\n{LISTE}\n\n"
        "Règle : n'utilise \"autre\" QUE pour les lignes qui ne sont PAS un vrai produit "
        "(promo, coupon, remise, total, numéro de carte). Pour tout vrai produit, choisis "
        "toujours la meilleure sous-catégorie, jamais \"autre\".\n\n"
        f"Articles :\n{liste_articles}\n\n"
        "Réponds UNIQUEMENT par un objet JSON {nom_article_exact: sous_catégorie}, "
        "par ex. {\"ICE BLACKCOFFE\": \"café\", \"DONAT GULA\": \"boulangerie\"}."
    )
    try:
        r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                        think=False, options={"temperature": 0, "num_predict": 600})
        txt = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S)
        a, b = txt.find("{"), txt.rfind("}")
        d = json.loads(txt[a:b + 1]) if a != -1 and b > a else {}
    except Exception as e:
        print(f"    [warn] ticket échec LLM : {str(e)[:80]}", flush=True)
        d = {}
    return {nm: _match(d.get(nm, "")) for nm in noms}


def main():
    ds = load_dataset("naver-clova-ix/cord-v2")["test"]
    spec = json.loads((ROOT / "data/eval/eval_sample_test_100.json").read_text(encoding="utf-8"))
    out_path = ROOT / "data" / "eval" / "cord_gt_categorise.json"
    resultats = []
    n_art = 0
    for n, idx in enumerate(spec["indices"], 1):
        gt = json.loads(ds[idx]["ground_truth"])["gt_parse"]
        menu = gt.get("menu", [])
        if isinstance(menu, dict):
            menu = [menu]
        noms = [it["nm"] for it in menu if it.get("nm")]
        mapping = classify_ticket(noms) if noms else {}
        for it in menu:                       # on AUGMENTE le gt_parse en place
            if not it.get("nm"):
                continue
            sous = mapping.get(it["nm"], "autre")
            it["categorie"] = NOM_TO_GROUPE[sous]       # catégorie = groupe (6 catégories)
            it["sous_categorie"] = sous                 # sous-catégorie = nom fin
            n_art += 1
        gt["menu"] = menu
        resultats.append({"index": idx, "gt_parse": gt})
        if n % 20 == 0:
            print(f"  {n}/100 tickets ({n_art} articles)", flush=True)
    out_path.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GT CORD catégorisé écrit : {out_path}  ({len(resultats)} tickets, {n_art} articles)")


if __name__ == "__main__":
    main()
