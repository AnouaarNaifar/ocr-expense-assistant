"""OCR vision des 100 tickets CORD avec qwen2.5vl (via Ollama) + CER/WER.

Génération longue (~25 min). À lancer une seule fois ; le notebook lit ensuite les sorties.
Prérequis : `ollama serve` lancé, modèle `qwen2.5vl:7b` présent.

Sorties :
  data/ocr/ocr_qwenvl_test_100.jsonl          (détail par ticket : index, cer, wer, textes)
  data/ocr/ocr_qwenvl_test_100_summary.json   (moyennes / médianes)

Usage : python scripts/run_qwenvl_ocr.py
"""
import io
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
import jiwer
import ollama

ROOT = Path(__file__).resolve().parents[1]
VL_MODEL = "qwen2.5vl:7b"
PROMPT = (
    "Transcris fidèlement TOUT le texte visible sur ce ticket de caisse, "
    "ligne par ligne, de haut en bas, exactement comme écrit. "
    "Ne traduis pas, n'ajoute aucun commentaire, aucune explication, "
    "aucune mise en forme markdown. Donne uniquement le texte brut."
)


def reference_text(example):
    """Texte complet du ticket = tous les mots de valid_line, dans l'ordre."""
    gt = json.loads(example["ground_truth"])
    lignes = []
    for line in gt.get("valid_line", []):
        mots = [w.get("text", "") for w in line.get("words", []) if w.get("text")]
        if mots:
            lignes.append(" ".join(mots))
    return "\n".join(lignes)


def normalize(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def png_bytes(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


# Un ticket réaliste dépasse rarement ~1500 caractères ; 4000 laisse une large marge.
MAX_CHARS = 4000

def detect_anomaly(text):
    """Signale une sortie OCR vraisemblablement cassée, SANS vérité terrain.

    Heuristiques intrinsèques (utilisables en production, où il n'y a pas de GT) :
    sortie vide, trop longue, un caractère répété en longue série, ou un caractère
    qui domine le texte. Retourne une raison (str) ou None si la sortie paraît saine.
    """
    t = text.strip()
    if len(t) < 3:
        return "sortie vide ou trop courte"
    if len(t) > MAX_CHARS:
        return f"sortie trop longue ({len(t)} car)"
    m = re.search(r"(.)\1{40,}", t)  # même caractère répété >40 fois d'affilée
    if m:
        return f"répétition du caractère {m.group(1)!r}"
    compte = Counter(ch for ch in t if not ch.isspace())
    if compte:
        ch, n = compte.most_common(1)[0]
        if n / sum(compte.values()) > 0.5:
            return f"caractère {ch!r} domine ({n / sum(compte.values()):.0%})"
    return None


# Jeux d'options escaladant la sévérité anti-répétition d'un essai à l'autre.
_OPTIONS = [
    {"temperature": 0, "num_predict": 512, "repeat_penalty": 1.3},
    {"temperature": 0, "num_predict": 384, "repeat_penalty": 1.5},
]

def ocr_qwenvl(image, max_essais=2):
    """Transcrit l'image ; si la sortie est anormale, relance avec des garde-fous
    plus stricts. Retourne (texte, anomalie_restante_ou_None)."""
    img = png_bytes(image)
    dernier = ""
    for i in range(max_essais):
        resp = ollama.chat(
            model=VL_MODEL,
            messages=[{"role": "user", "content": PROMPT, "images": [img]}],
            options=_OPTIONS[min(i, len(_OPTIONS) - 1)],
        )
        dernier = resp["message"]["content"]
        if detect_anomaly(dernier) is None:
            return dernier, None
    return dernier, detect_anomaly(dernier)  # anomalie persistante -> on la signale


def main():
    test = load_dataset("naver-clova-ix/cord-v2")["test"]
    spec = json.loads((ROOT / "data/eval/eval_sample_test_100.json").read_text(encoding="utf-8"))
    indices = spec["indices"]

    out_dir = ROOT / "data" / "ocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ocr_qwenvl_test_100.jsonl"

    results = []
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        for n, idx in enumerate(indices, 1):
            ex = test[idx]
            ref = reference_text(ex)
            hyp, anomalie = ocr_qwenvl(ex["image"])
            ref_n, hyp_n = normalize(ref), normalize(hyp)
            if not ref_n:
                continue
            rec = {
                "index": idx,
                "cer": jiwer.cer(ref_n, hyp_n),
                "wer": jiwer.wer(ref_n, hyp_n),
                "ref_text": ref,
                "ocr_text": hyp,
            }
            if anomalie:  # sortie encore suspecte après relances -> on la trace
                rec["anomaly"] = anomalie
                print(f"  [ANOMALIE] ticket {idx} : {anomalie}", flush=True)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)
            if n % 10 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(indices)}  ({el:.0f}s, ~{el / n:.1f}s/ticket)", flush=True)

    cers = [r["cer"] for r in results]
    wers = [r["wer"] for r in results]
    resume = {
        "n": len(results),
        "model": VL_MODEL,
        "cer_moyen": round(statistics.mean(cers), 4),
        "cer_median": round(statistics.median(cers), 4),
        "wer_moyen": round(statistics.mean(wers), 4),
        "wer_median": round(statistics.median(wers), 4),
        "anomalies": sum(1 for r in results if r.get("anomaly")),
    }
    (out_dir / "ocr_qwenvl_test_100_summary.json").write_text(
        json.dumps(resume, indent=2), encoding="utf-8"
    )
    print("RESUME:", json.dumps(resume))
    print(f"Terminé en {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
