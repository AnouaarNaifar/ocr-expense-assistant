# Assistant intelligent de gestion des dépenses (OCR + LLM + IA générative)

Projet scolaire (IA générative + NLP). Pipeline : ticket → OCR → extraction
JSON (LLM) → base → rapports/Q&A/prévision. Priorité : NLP et IA générative.

## Avancement

> 📓 Le détail complet de chaque étape (objectifs, essais, décisions et pourquoi, problèmes
> rencontrés, validations) est consigné dans **[`docs/JOURNAL.md`](docs/JOURNAL.md)**.
> Concepts clés du pipeline (lecture vs extraction, architectures) :
> **[`docs/pipeline_concepts.md`](docs/pipeline_concepts.md)**.
> Couverture du programme de cours (IA Gen + NLP) : **[`docs/couverture_cours.md`](docs/couverture_cours.md)**.

| Étape | Sujet | État |
|---|---|---|
| 0 | Mise en place | ✅ |
| 1 | Exploration CORD | ✅ |
| 2 | OCR léger (Tesseract) | ✅ |
| 3 | Extraction (règles / zero-shot / few-shot) | ✅ |
| 4 | SQLite + synthétique + classification | 🚧 en cours |
| 5 | Rapports + vérif chiffres + Q&A | ⬜ |
| 6 | Prévision + Streamlit | ⬜ |
| 7 | Finalisation (tests, gel v1.0) | ⬜ |

## Résultats clés
- Environnement opérationnel : Tesseract 5.4.0, Ollama + `qwen3`, config via `.env`.
- Dataset CORD v2 exploré ; échantillon d'éval figé (100 tickets, seed=42) dans
  `data/eval/eval_sample_test_100.json`. Donnée non versionnée : récupérée via
  `datasets.load_dataset` (cache HuggingFace local, hors repo).
- OCR Tesseract (baseline) sur les 100 tickets : CER médian ≈ 0,75 (moyen ≈ 0,72).
  9 variantes de prétraitement testées, aucune ne bat la baseline.
- OCR vision `qwen2.5vl` comparé à Tesseract : **CER médian ≈ 0,12** (÷6, gain 84 %),
  retenu comme entrée de l'étape 3. Garde-fou anti-boucle (`num_predict`) pour 3 tickets
  emballés. Métriques expliquées dans `docs/metriques_cer_wer.md`.
- Extraction des montants (total/subtotal/tax) via `qwen3` : **F1 macro règles 0,59 <
  zero-shot 0,77 < few-shot 0,81**. Few-shot retenu. `think=False` indispensable (qwen3
  raisonne et renvoyait des réponses vides).
- Extraction des articles (`nm`/`cnt`/`price`, notebook 03b) : few-shot F1 prix 0,81,
  F1 nom+prix 0,58 (le nom est bruité par l'OCR), quantité fiable (acc ~0,89). CORD n'a
  **pas de date** → dates à synthétiser à l'étape 4 (ou dataset SROIE en option).
- **Étape 4 (en cours)** : base SQLite (`user`/`categorie`/`ticket`/`line_item`) + taxonomie
  **6 postes / 45 catégories** (définitions dans `data/taxonomie.json`). **Dataset synthétique
  unifié** `data/tickets/` = **160 tickets / 673 articles** (courses 60 + receipts_eval 100),
  schéma unique, catégories *baked*. Base régénérable : `python src/build_db.py`.
  **Rôles** : CORD = lecture/extraction (benchmark) · synthétiques = **classification**.
  Prochain : entraîner un classifieur de catégories (TF-IDF/LogReg vs LLM), puis prédire CORD.

## Pipeline de bout en bout

Les composants retenus (OCR vision + extraction few-shot) sont consolidés dans
**`src/pipeline.py`** — c'est l'entrée unique qui sera utilisée par l'app (étape 4+) :

```
process(image) :  image ─[qwen2.5vl]→ texte OCR ─[qwen3 few-shot]→ montants + articles
   → { total_price, subtotal_price, tax_price, menu:[{nm,cnt,price}...], ocr_text, ocr_anomaly }
```

Démo : `python src/pipeline.py --n 3` (nécessite `ollama serve` + `qwen2.5vl:7b` et `qwen3`).

## Installation
1. Créer/activer le venv `venv_expense_assistant`.
2. `pip install -r requirements.txt`
3. Copier `.env.example` en `.env` et remplir les valeurs.
4. Installer Tesseract (Windows : `winget install -e --id UB-Mannheim.TesseractOCR`).
