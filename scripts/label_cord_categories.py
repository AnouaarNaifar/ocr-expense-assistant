"""Brouillon de vérité terrain « catégorie » pour CORD (à VALIDER à la main).

Pour chaque article des 100 tickets CORD (split test), propose une sous-catégorie (nom fin)
de la taxonomie via qwen3, et en déduit la catégorie (groupe). Sert d'évaluateur de la
classification — À CONDITION d'être validé par un humain OU comparé à un classifieur d'une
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


def classifie(nom_article):
    prompt = (
        "Tu classes un article de ticket de caisse dans UNE sous-catégorie de dépense.\n"
        "Choisis EXACTEMENT une valeur parmi cette liste (réponds par le seul nom, rien d'autre) :\n"
        f"{LISTE}\n\n"
        f"Article : \"{nom_article}\"\n"
        "Si l'article n'est pas un vrai produit (promo, coupon, remise, total) ou ne correspond "
        "à rien, réponds : autre\nSous-catégorie :"
    )
    try:
        r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                        think=False, options={"temperature": 0, "num_predict": 20})
    except Exception as e:  # hoquet GPU/serveur : on ne fait pas planter tout le run
        print(f"    [warn] échec LLM sur {nom_article!r} : {str(e)[:80]}", flush=True)
        return "autre"
    out = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip().lower()
    # retrouve la sous-catégorie citée (match sur nom normalisé)
    for nom in NOMS:
        if nom.lower() in out:
            return nom
    return "autre"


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
        for it in menu:                       # on AUGMENTE le gt_parse en place
            if not it.get("nm"):
                continue
            sous = classifie(it["nm"])
            it["categorie"] = NOM_TO_GROUPE[sous]       # catégorie = groupe (6 postes)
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
