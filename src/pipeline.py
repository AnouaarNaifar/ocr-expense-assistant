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


def _ask_llm(prompt, num_predict, schema=None):
    # think=False : qwen3 raisonne sinon et renvoie des réponses vides (cf. étape 3).
    # schema : JSON schema imposé à la sortie (structured output Ollama) -> types garantis.
    r = ollama.chat(
        model=LLM,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format=schema,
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
    # Ex. 3 : pas de quantité, séparateur virgule, ligne d'option (topping) -> 1 objet par
    # ligne de prix ; "TOTAL ITEMS" n'est PAS un nombre d'objets à produire.
    'Exemple 3 :\n'
    'Texte OCR : "MILK TEA (M) 20,000\\nPEARL (M) 3,000\\nSUB TOTAL 23,000\\n'
    'TOTAL ITEMS 1\\nCASH 50,000"\n'
    'JSON : {"menu": [{"nm": "MILK TEA (M)", "cnt": null, "price": "20,000"}, '
    '{"nm": "PEARL (M)", "cnt": null, "price": "3,000"}]}\n\n'
)

# Sortie contrainte : cnt et price ne peuvent pas recevoir n'importe quoi.
_SCHEMA_ARTICLES = {
    "type": "object",
    "properties": {
        "menu": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nm": {"type": ["string", "null"]},
                    "cnt": {"type": ["string", "null"]},
                    "price": {"type": ["string", "null"]},
                },
                "required": ["nm", "cnt", "price"],
            },
        }
    },
    "required": ["menu"],
}

_RE_QTE = re.compile(r"^\s*[xX]?\s*(\d{1,2})(?:[.,]0{1,2})?\s*[xX]?\s*$")   # 1, 2, x3, 2.00 (pas 25.000)
_RE_MONTANT = re.compile(r"^\s*[-]?[A-Z]{0,3}\s*\d{1,3}(?:[.,\s]?\d{3})*(?:[.,]\d{1,2})?\s*$")


def _nature(v):
    """Classe une valeur extraite : 'qte', 'montant', 'texte' ou None."""
    if v is None or str(v).strip() == "":
        return None
    s = str(v)
    if _RE_QTE.match(s):
        return "qte"
    if _RE_MONTANT.match(s):
        return "montant"
    return "texte"


def _corriger_article(it):
    """Garde-fou déterministe : remet chaque valeur dans le bon champ selon sa forme.

    Ex. {"nm": "JASMIN MT", "cnt": "24000", "price": "COCONUT JELLY"} -> le montant va
    dans price, le texte dans nm. Une 2e valeur texte est renvoyée à part (article perdu).
    """
    vals = [it.get(k) for k in CHAMPS_ARTICLE]
    natures = [_nature(v) for v in vals]
    if natures[1] in (None, "qte") and natures[2] in (None, "montant", "qte"):
        return [it]                                  # déjà cohérent (cas normal)
    textes = [v for v, n in zip(vals, natures) if n == "texte"]
    montants = [v for v, n in zip(vals, natures) if n == "montant"]
    qtes = [v for v, n in zip(vals, natures) if n == "qte"]
    out = {"nm": textes[0] if textes else None,
           "cnt": qtes[0] if qtes else None,
           "price": montants[0] if montants else (qtes[1] if len(qtes) > 1 else None)}
    res = [out]
    for t in textes[1:]:                             # nom orphelin -> article sans prix
        res.append({"nm": t, "cnt": None, "price": None})
    return res


# Préfixes parasites à retirer du nom, en tête : tag crochet, code produit, petite quantité.
_RE_TAG = re.compile(r"^\s*\[[^\]]*\]\s*")              # "[REG] "
_RE_CODE = re.compile(r"^\s*\d{3,}(?:[-/]\d+)*\s+")     # "0571-1854 ", "1002-0060 "
_RE_QTE_TETE = re.compile(r"^\s*(\d{1,2})\s+(?=\D)")    # "1 EGG TART" -> qté 1 + "EGG TART"


def _nettoyer_nom(it):
    """Nettoie le nom : retire en boucle tag / code produit / quantité collés en tête,
    et bascule la quantité vers `cnt` (si `cnt` est vide). Le modèle duplique parfois
    la quantité (dans `cnt` ET `nm`) -> on strippe `nm` même si `cnt` est déjà rempli.
    Restaure l'appariement avec le nom de la vérité terrain sans défaire l'anti-swap.
    """
    nom = it.get("nm")
    if not isinstance(nom, str):
        return it
    qte = None
    while True:
        nom2 = _RE_TAG.sub("", _RE_CODE.sub("", nom))   # tag + code produit
        m = _RE_QTE_TETE.match(nom2)
        if m:
            qte = qte or m.group(1)                      # 1re quantité vue -> cnt
            nom2 = nom2[m.end():]
        if nom2 == nom:                                  # plus rien à retirer
            break
        nom = nom2
    if qte and not (it.get("cnt") or "").strip():
        it["cnt"] = qte
    it["nm"] = nom.strip() or None
    return it


def extract_articles(texte):
    schema = ('Renvoie UNIQUEMENT un objet JSON de la forme '
              '{"menu": [{"nm": nom, "cnt": quantité, "price": prix}, ...]}. '
              'Un objet par ligne d\'article ayant un prix (y compris les options/suppléments). '
              '"nm" = le texte du nom ; "cnt" = la quantité (petit entier, souvent absente -> null) ; '
              '"price" = le montant de la ligne. Ne mets JAMAIS un nom dans "price" ni un montant '
              'dans "cnt". Mets null si une valeur manque. '
              "Montants et noms tels qu'écrits. N'inclus PAS les totaux/taxes/paiements.")
    prompt = (f"{_EX_ARTICLES}Tu extrais la liste des articles d'un ticket depuis son texte OCR.\n"
              f"{schema}\n\nTexte OCR :\n<<<\n{texte}\n>>>\nRéponds uniquement par le JSON.")
    d = _ask_llm(prompt, num_predict=800, schema=_SCHEMA_ARTICLES)
    menu = d.get("menu", []) if isinstance(d, dict) else []
    if isinstance(menu, dict):
        menu = [menu]
    articles = [{k: it.get(k) for k in CHAMPS_ARTICLE} for it in menu if isinstance(it, dict)]
    return [_nettoyer_nom(a) for it in articles for a in _corriger_article(it)]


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
