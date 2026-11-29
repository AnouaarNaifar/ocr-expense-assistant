"""Pipeline de bout en bout : image de ticket -> enregistrement structuré.

Chaîne les composants **retenus** aux étapes précédentes :
    image ──OCR vision (qwen2.5vl, étape 2b)──► texte brut
          ──extraction few-shot (qwen3, étapes 3/3b)──► {montants + articles}

Usage (Python) :
    from src.pipeline import process
    rec = process(image_pil)   # -> dict structuré

Usage (CLI, démo sur l'échantillon d'éval) :
    python src/pipeline.py --n 3

Prérequis : `ollama serve` lancé + modèles `qwen2.5vl:7b` et `qwen3`.
"""
import argparse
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

# On réutilise l'OCR vision validé (avec garde-fous anti-boucle) du script étape 2b.
sys.path.insert(0, str(ROOT / "scripts"))
from run_qwenvl_ocr import ocr_qwenvl  # noqa: E402  (image) -> (texte, anomalie)

CHAMPS_MONTANTS = ["total_price", "subtotal_price", "tax_price"]
CHAMPS_ARTICLE = ["nm", "cnt", "price"]


# --------------------------------------------------------------------------- #
# Appel LLM + parsing JSON robuste
# --------------------------------------------------------------------------- #
def _parse_json(txt):
    """Isole un objet JSON d'une réponse LLM (retire <think>, les ``` et le bruit)."""
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    txt = txt.replace("```json", "").replace("```", "")
    a, b = txt.find("{"), txt.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(txt[a:b + 1])
        except json.JSONDecodeError:
            return {}
    return {}


def _ask_llm(prompt, num_predict):
    # think=False : qwen3 raisonne sinon et renvoie des réponses vides (cf. étape 3).
    r = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0, "num_predict": num_predict},
    )
    return _parse_json(r["message"]["content"])


# --------------------------------------------------------------------------- #
# Extraction des montants d'en-tête (few-shot — meilleure approche, étape 3)
# --------------------------------------------------------------------------- #
_EX_MONTANTS = (
    'Exemple 1 :\n'
    'Texte OCR : "KOPI ABC\\n1 Latte 25.000\\nSubtotal 25.000\\nPajak 10% 2.500\\nTotal 27.500"\n'
    'JSON : {"total_price": "27.500", "subtotal_price": "25.000", "tax_price": "2.500"}\n\n'
    'Exemple 2 :\n'
    'Texte OCR : "WARUNG XYZ\\n2 Nasi 30.000\\nTotal 30.000\\nCash 50.000\\nChange 20.000"\n'
    'JSON : {"total_price": "30.000", "subtotal_price": null, "tax_price": null}\n\n'
)


def extract_montants(texte):
    schema = ("Renvoie UNIQUEMENT un objet JSON avec ces 3 clés (valeur = le montant tel "
              "qu'écrit sur le ticket, ou null si absent) : total_price, subtotal_price, tax_price.")
    prompt = (f"{_EX_MONTANTS}Tu extrais des informations d'un ticket de caisse à partir "
              f"de son texte OCR.\n{schema}\n\nTexte OCR :\n<<<\n{texte}\n>>>\n"
              "Réponds uniquement par le JSON, sans commentaire.")
    d = _ask_llm(prompt, num_predict=300)
    return {c: d.get(c) for c in CHAMPS_MONTANTS}


# --------------------------------------------------------------------------- #
# Extraction des articles (few-shot — meilleure approche, étape 3b)
# --------------------------------------------------------------------------- #
_EX_ARTICLES = (
    'Exemple 1 :\n'
    'Texte OCR : "KOPI ABC\\n2 Latte 25.000\\n1 Donut 10.000\\nSubtotal 35.000\\nTotal 35.000"\n'
    'JSON : {"menu": [{"nm": "Latte", "cnt": "2", "price": "25.000"}, '
    '{"nm": "Donut", "cnt": "1", "price": "10.000"}]}\n\n'
    'Exemple 2 :\n'
    'Texte OCR : "WARUNG XYZ\\nNasi Goreng 30.000\\nTotal 30.000\\nCash 50.000"\n'
    'JSON : {"menu": [{"nm": "Nasi Goreng", "cnt": null, "price": "30.000"}]}\n\n'
)


def extract_articles(texte):
    schema = ('Renvoie UNIQUEMENT un objet JSON de la forme '
              '{"menu": [{"nm": nom, "cnt": quantité, "price": prix}, ...]}. '
              'Un objet par article acheté. Mets null si une valeur manque. '
              "Montants et noms tels qu'écrits. N'inclus PAS les totaux/taxes/paiements.")
    prompt = (f"{_EX_ARTICLES}Tu extrais la liste des articles d'un ticket depuis son texte OCR.\n"
              f"{schema}\n\nTexte OCR :\n<<<\n{texte}\n>>>\nRéponds uniquement par le JSON.")
    d = _ask_llm(prompt, num_predict=800)
    menu = d.get("menu", []) if isinstance(d, dict) else []
    if isinstance(menu, dict):
        menu = [menu]
    return [{k: it.get(k) for k in CHAMPS_ARTICLE} for it in menu if isinstance(it, dict)]


# --------------------------------------------------------------------------- #
# Pipeline complet
# --------------------------------------------------------------------------- #
def process(image):
    """Image PIL -> enregistrement structuré (montants + articles + texte OCR)."""
    texte, anomalie = ocr_qwenvl(image)
    montants = extract_montants(texte)
    articles = extract_articles(texte)
    return {
        **montants,
        "menu": articles,
        "ocr_text": texte,
        "ocr_anomaly": anomalie,
    }


def _demo(n):
    """Démo : applique le pipeline aux n premiers tickets de l'échantillon d'éval."""
    from datasets import load_dataset

    ds = load_dataset("naver-clova-ix/cord-v2")["test"]
    spec = json.loads((ROOT / "data/eval/eval_sample_test_100.json").read_text(encoding="utf-8"))
    for idx in spec["indices"][:n]:
        rec = process(ds[idx]["image"])
        rec.pop("ocr_text", None)  # trop long pour l'affichage
        print(f"--- ticket {idx} ---")
        print(json.dumps(rec, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline ticket -> structuré (démo).")
    ap.add_argument("--n", type=int, default=2, help="nb de tickets de démo")
    _demo(ap.parse_args().n)
