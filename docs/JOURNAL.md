# Journal de bord

## Étape 2 — OCR léger avec Tesseract (26/11/2026)

**Objectif :** lire les 100 tickets de l'échantillon avec Tesseract et mesurer la qualité
de lecture (CER/WER) contre le texte de référence reconstruit depuis `valid_line`.

**Tâches réalisées :**
- OCR Tesseract (`pytesseract`, `lang=eng`, chemin via `.env`) sur les 100 tickets.
- Référence = concaténation des mots de `valid_line` (tout le texte du ticket), normalisée
  (minuscules + espaces compressés) avant comparaison.
- CER/WER par ticket via `jiwer` → `data/ocr/ocr_tesseract_test_100.jsonl` + résumé
  `data/ocr/ocr_tesseract_test_100_summary.json`.
- Document de référence `docs/metriques_cer_wer.md` (définition et calcul de CER/WER).

**Essais :**

| Élément | Paramètre | Résultat | Remarque |
|---|---|---|---|
| OCR baseline | raw, `--psm 3` | CER moy 0,72 / WER moy 0,93 | retenu |
| Prétraitement | 9 variantes (gray, up×2/3, Otsu, autocontrast, psm 4/6) | tous ≥ baseline | aucun n'améliore |

**Décisions retenues et pourquoi :**
- **Référence = `valid_line`** (et non `gt_parse`) : on juge l'OCR *pur* (lecture de tout le
  texte) ; `gt_parse` (champs structurés) est réservé à l'extraction (étape 3).
- **Baseline brute retenue** : 9 variantes de prétraitement/segmentation testées, aucune ne
  bat la baseline. Tesseract fait déjà N&B + binarisation + scaling en interne ; upscaler
  une petite image nette ajoute du flou ; `--psm 6/4` casse la mise en page du ticket.
- **On ne nettoie que ce qui améliore, mesure à l'appui** : pas de prétraitement « par principe ».

**Problèmes rencontrés / solutions :**
- `nbconvert --execute` utilisait un mauvais kernel (`python3` global, sans les deps) →
  venv enregistré comme kernel `expense_assistant`, exécution via ce kernel.
- CER élevé en partie artefact de mesure (ordre des mots `valid_line` vs ordre de lecture,
  virgule/point `60,000`/`60.000`), pas une cécité de l'OCR → motive l'extraction LLM.

**Validations cochées :**
- [x] OCR exécuté sur les 100 tickets, CER/WER calculés
- [x] sorties sauvegardées (`data/ocr/`)
- [x] prétraitement testé et tranché par la mesure
- [x] métriques documentées (`docs/metriques_cer_wer.md`)

**Tag :** `etape-2`

## Étape 1 — Exploration de CORD v2 (26/11/2026)

**Objectif :** charger et comprendre le dataset `naver-clova-ix/cord-v2`, puis figer
un échantillon d'évaluation reproductible pour les étapes OCR et extraction.

**Tâches réalisées :**
- Chargement de CORD v2 via `datasets.load_dataset` (splits train 800 / val 100 / test 100).
- Structure comprise : chaque exemple = `image` (PIL) + `ground_truth` (chaîne JSON) ;
  la clé `gt_parse` (menu, prix, `sub_total`, `total`) servira de vérité terrain.
- Échantillon d'éval figé : 100 tickets du split `test`, seed=42, sauvegardé dans
  `data/eval/eval_sample_test_100.json` (notebook `notebooks/01_exploration_cord.ipynb`).

**Décisions retenues et pourquoi :**
- **Donnée non versionnée** : on ne met pas les ~2 Go d'images dans git. On versionne
  seulement la « recette » (dataset + split + seed + indices) ; `load_dataset` récupère
  le reste depuis le cache HuggingFace local (`~/.cache/huggingface`, hors repo).
- **`data/eval/` et non `data/processed/`** : le fichier est un manifeste d'indices, pas
  de la donnée transformée — le nom `processed` aurait été trompeur.
- **Seed fixe (42)** : même sous-ensemble pour l'OCR (étape 2) et l'extraction (étape 3),
  comparaisons reproductibles.

**À noter :**
- Le split `test` ne faisant que 100 lignes, l'échantillon de 100 reprend tout le split ;
  la seed n'aura un effet de tri réel que sur un split plus grand.
- Cache HuggingFace : Parquet (format de transport, téléchargé) converti une fois en Arrow
  (format de travail, memory-mapping) — d'où l'étape « Generating split » au 1er run.

**Validations cochées :**
- [x] CORD téléchargé et chargeable
- [x] structure comprise (splits, image, `ground_truth`/`gt_parse`)
- [x] échantillon de 100 tickets figé et sauvegardé
- [x] donnée brute hors git, récupérable via `load_dataset`

**Tag :** `etape-1`

## Étape 0 — Mise en place (25-26/11/2026)

**Objectif :** préparer l'environnement de travail (dépôt, venv, dépendances,
Tesseract, test du LLM) avant de commencer le cœur NLP.

**Tâches réalisées :**
- Dépôt git initialisé, venv `venv_expense_assistant` (Python 3.12).
- Tesseract installé (v5.4.0, build UB Mannheim) via winget, langue `eng`.
- Ollama vérifié : modèles `qwen3` (texte) et `qwen2.5vl:7b` (vision) présents.
- `.gitignore` corrigé (venv, .env, données volumineuses, cache).
- `.env` / `.env.example` créés : modèle LLM et chemin Tesseract en variables.
- Script `src/test_llm.py` : appel `qwen3` via Ollama → réponse OK.

**Essais :**

| Élément | Paramètre | Résultat | Remarque |
|---|---|---|---|
| OCR | Tesseract 5.4.0, `eng` | installé, `--version` OK | langue suffisante pour CORD |
| LLM | `qwen3` via Ollama | réponse cohérente | lecture `.env` validée |

**Décisions retenues et pourquoi :**
- **Tesseract seul** comme OCR : baseline classique reconnue, produit un bruit
  mesurable (CER/WER) utile pour la comparaison texte parfait vs texte OCR.
- **`qwen3`** comme LLM texte par défaut : local, gratuit, déjà installé.
- `qwen2.5vl` noté comme piste OCR « bonus » pour le rapport, hors architecture.
- Nom du modèle et chemins dans `.env` (jamais en dur) → reproductibilité + secrets protégés.

**Problèmes rencontrés / solutions :**
- Tesseract absent au départ → installé via `winget` (UB-Mannheim.TesseractOCR).
- Tesseract pas sur le PATH → on pointera `pytesseract` via `TESSERACT_CMD` du `.env`.
- `.gitignore` ignorait `venv/` au lieu du vrai nom → corrigé en `venv_expense_assistant/`.

**Validations cochées :**
- [x] dépôt + venv + Python
- [x] Tesseract installé et vérifié
- [x] LLM joignable et répond
- [x] secrets/config hors du code (`.env`)

**Tag :** `etape-0`
