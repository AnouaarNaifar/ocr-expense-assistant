# Livrable — Assistant intelligent de gestion des dépenses

Synthèse des résultats et des **approches retenues**. Détail complet des étapes :
[`docs/JOURNAL.md`](docs/JOURNAL.md) · concepts : [`docs/pipeline_concepts.md`](docs/pipeline_concepts.md) ·
métriques : [`docs/metriques_cer_wer.md`](docs/metriques_cer_wer.md).

Évaluation sur **100 tickets** (split `test` de `naver-clova-ix/cord-v2`, seed=42).

---

## Pipeline retenu (bout en bout)

```
image ──[qwen2.5vl]──► texte OCR ──[qwen3 few-shot]──► montants + articles
        OCR vision                 extraction
   → { total_price, subtotal_price, tax_price, menu:[{nm,cnt,price}...] }
```
Code : [`src/pipeline.py`](src/pipeline.py) — fonction `process(image)`.

---

## Étape 2 — OCR (lecture) · métrique : CER / WER

| Approche | CER médian | WER médian | |
|---|---|---|---|
| Tesseract (baseline) | 0,75 | 0,96 | |
| **qwen2.5vl (vision)** | **0,12** | **0,21** | ✅ **RETENUE** (÷6 sur le CER) |

> ✅ **Meilleure approche : OCR vision `qwen2.5vl`.** Sur les 32 tickets où Tesseract échoue
> totalement (CER≥1), la vision lit à CER médian 0,08. 9 variantes de prétraitement image
> testées sur Tesseract : **aucune n'améliore** la baseline.

---

## Étape 3 — Extraction des montants · métrique : F1 par champ

| Approche | total | subtotal | tax | F1 macro | |
|---|---|---|---|---|---|
| Règles | 0,69 | 0,62 | 0,45 | 0,59 | |
| Zero-shot `qwen3` | 0,86 | 0,80 | 0,64 | 0,77 | |
| **Few-shot `qwen3`** | **0,90** | **0,84** | **0,68** | **0,81** | ✅ **RETENUE** |

> ✅ **Meilleure approche : few-shot `qwen3`.** Progression nette règles < zero-shot < few-shot.
> `tax_price` reste le champ le plus difficile (souvent absent/ambigu).

---

## Étape 3b — Extraction des articles · métrique : F1 de liste

| Approche | F1 nom+prix | F1 nom+qté+prix | F1 prix | acc qté | |
|---|---|---|---|---|---|
| Règles | 0,44 | 0,41 | 0,59 | 0,92 | |
| Zero-shot `qwen3` | 0,50 | 0,42 | 0,77 | 0,84 | |
| **Few-shot `qwen3`** | **0,58** | **0,52** | **0,81** | 0,89 | ✅ **RETENUE** |

> ✅ **Meilleure approche : few-shot `qwen3`.** Le prix et la quantité s'extraient bien ;
> le **nom** est le maillon faible (bruit OCR sur les libellés).

---

## Synthèse des choix

| Brique | Approche retenue | Justifiée par |
|---|---|---|
| OCR | **qwen2.5vl** (vision) | CER médian 0,12 vs 0,75 |
| Extraction montants | **few-shot** qwen3 | F1 macro 0,81 |
| Extraction articles | **few-shot** qwen3 | F1 prix 0,81 |
| Garde-fous | `num_predict`+`repeat_penalty` (OCR), `think=False` (qwen3), détecteur d'anomalie, parsing JSON robuste | fiabilité |

**Point méthodo :** 100 % **inférence** (modèles pré-entraînés), **aucun entraînement**.
Évaluation sur vérité terrain réelle (`gt_parse`) ; few-shot écrits à la main (pas de fuite).
