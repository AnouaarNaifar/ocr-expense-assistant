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


def ocr_qwenvl(image):
    resp = ollama.chat(
        model=VL_MODEL,
        messages=[{"role": "user", "content": PROMPT, "images": [png_bytes(image)]}],
        # Garde-fous anti-boucle : plafond de tokens + pénalité de répétition.
        # Un ticket fait ~100-300 car ; 512 tokens suffisent largement et coupent
        # les rares emballements où le modèle répète une ligne à l'infini.
        options={"temperature": 0, "num_predict": 512, "repeat_penalty": 1.3},
    )
    return resp["message"]["content"]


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
            hyp = ocr_qwenvl(ex["image"])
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
    }
    (out_dir / "ocr_qwenvl_test_100_summary.json").write_text(
        json.dumps(resume, indent=2), encoding="utf-8"
    )
    print("RESUME:", json.dumps(resume))
    print(f"Terminé en {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
