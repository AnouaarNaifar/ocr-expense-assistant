# Assistant intelligent de gestion des dépenses (OCR + LLM + IA générative)

Projet scolaire (IA générative + NLP). Pipeline : ticket → OCR → extraction
JSON (LLM) → base → rapports/Q&A/prévision. Priorité : NLP et IA générative.

## Avancement

> 📄 Le rapport complet du projet (objectifs, architecture, choix de modèles, validation
> chiffrée et couverture du programme IA Gen + NLP) est fourni dans
> **`rapport_ocr_expense_assistant.pdf`**, à la racine de ce dépôt.

| Étape | Sujet | État |
|---|---|---|
| 0 | Mise en place | ✅ |
| 1 | Exploration CORD | ✅ |
| 2 | OCR léger (Tesseract) | ✅ |
| 3 | Extraction (règles / zero-shot / few-shot) | ✅ |
| 4 | SQLite + synthétique + classification | ✅ |
| 5 | Rapports (dashboard + PDF) · vérif chiffres · Q&A | ✅ dashboard + PDF + Q&A (RAG) |
| 6 | Streamlit | ✅ |
| 7 | Finalisation (tests, gel v1.0) | ✅ tests (23 pytest) · gel v1.0 à poser |

## Résultats clés
- Environnement opérationnel : Tesseract 5.4.0, Ollama + `qwen3`, config via `.env`.
- Dataset CORD v2 exploré ; échantillon d'éval figé (100 tickets, seed=42) dans
  `data/eval/eval_sample_test_100.json`. Donnée non versionnée : récupérée via
  `datasets.load_dataset` (cache HuggingFace local, hors repo).
- OCR Tesseract (baseline) sur les 100 tickets : CER médian ≈ 0,75 (moyen ≈ 0,72).
  9 variantes de prétraitement testées, aucune ne bat la baseline.
- OCR vision `qwen2.5vl` comparé à Tesseract : **CER médian ≈ 0,12** (÷6, gain 84 %),
  retenu comme entrée de l'étape 3. Garde-fou anti-boucle (`num_predict`) pour 3 tickets
  emballés. Métriques (CER/WER) détaillées dans le rapport PDF.
- Extraction des montants (total/subtotal/tax) via `qwen3` : **F1 macro règles 0,59 <
  zero-shot 0,77 < few-shot 0,81**. Few-shot retenu. `think=False` indispensable (qwen3
  raisonne et renvoyait des réponses vides).
- Extraction des articles (`nm`/`cnt`/`price`, notebook 03b) : few-shot F1 prix 0,81,
  F1 nom+prix 0,58 (le nom est bruité par l'OCR), quantité fiable (acc ~0,89). CORD n'a
  **pas de date** → dates à synthétiser à l'étape 4 (ou dataset SROIE en option).
- **Étape 4 (en cours)** : base SQLite (`user`/`categorie`/`ticket`/`line_item`) + taxonomie
  **6 catégories / 45 sous-catégories** (définitions dans `data/taxonomie.json`). **Dataset synthétique
  unifié** `data/tickets/` = **160 tickets / 673 articles** (schéma unique, catégories *baked*).
  Base régénérable : `python src/build_db.py`. **Rôles** : CORD = lecture/extraction (benchmark)
  · synthétiques = **classification**.
- **Classification des catégories** (notebook `04`, 1er modèle *entraîné*) : prédire la catégorie
  d'un article depuis son **nom**. Jeu unifié (673 articles), cible `sous_categorie` (29) →
  catégorie (6) déduite. **Fuite de vocabulaire** (282 noms uniques/673) neutralisée par évaluation à
  **noms disjoints** (`StratifiedGroupKFold`). Déséquilibre géré (class_weight + **F1 macro**).
  **A (TF-IDF+LogReg) vs B (LLM `qwen3`)** sur le même test noms disjoints : catégorie F1 macro
  **0,37 vs 0,75** ; sous-cat **0,14 vs 0,42**. → TF-IDF **mémorise** / **LLM généralise** →
  **B retenu** pour prédire CORD.
- **CORD en base (étape 4 close)** : le modèle B a classé les **251 articles / 100 tickets CORD**
  (`cat_source='classifiee'`, cache `data/eval/cord_gt_categorise.json`), chargés par
  `src/build_db.py`. CORD n'ayant pas de date, dates **synthétisées** (seed=42, même fenêtre que
  le synthétique, `date_source='synthetique'`). Base finale : **260 tickets / 924 articles**
  (160/673 synthétiques *vérité terrain* + 100/251 CORD *classifiés*).
- **Couche de nettoyage/validation** (`src/cleaning.py`) : porte **unique** avant tout `INSERT`
  (CORD + synthétique, et `pipeline.py` à venir). Normalise, **comble les NULL** via l'invariant
  `prix = prix_unitaire × quantité` (sans jamais écraser une valeur présente → vérité terrain
  intacte, *testé : 0 écrasement*), et **signale** les anomalies dans une colonne `anomalie`
  (prix ≤ 0, incohérences, etc.). Comble 184→2 `prix_unitaire` manquants côté CORD.
- **Base unifiée en TND** (étape 5) : tous les montants convertis en **millimes TND** à la
  construction (`cleaning.vers_tnd`, échelle = minor units **ISO 4217** + taux de change fixes),
  pour des rapports **en montants** sur un seul jeu de données. `devise='TND'` partout, devise
  d'origine gardée dans `ticket.devise_origine`. Total unifié ≈ **53 692 TND**.
- **Dashboard de dépenses (étape 5)** : app **Streamlit** (`app.py`) sur toute la base, avec
  **filtres** (période, catégories, sous-catégories en cascade) dont les KPIs et graphiques se
  **recalculent en direct**, une zone **« Ajouter un ticket »** (photo/fichier → OCR+LLM → base,
  les graphiques se mettent à jour) et un **export PDF** du rapport filtré. Calcul/affichage
  séparés (`src/reports.py`, `src/report_charts.py`, `src/report_pdf.py`, `src/ingest.py`) ;
  graphiques conformes au skill *dataviz*. Lancer : `streamlit run app.py` (base construite via
  `python src/build_db.py`). Démo notebook : `notebooks/05_rapports.ipynb`.
- **Q&A en langage naturel (étape 5)** : `src/qa.py` + onglet dans l'app. **RAG + text-to-SQL** :
  récupération des sous-catégories pertinentes (**embeddings** Ollama avec repli **TF-IDF**) +
  schéma → **qwen3** génère une requête **SELECT** (garde-fou lecture seule + connexion read-only)
  → exécution → réponse en langage naturel. Couvre **RAG** (IA Gen) et **embeddings** (NLP).
  Optionnel pour une meilleure récupération : `ollama pull nomic-embed-text`.
- **Normalisation des noms d'articles (étape 5)** : `src/normalize_names.py` regroupe les
  quasi-doublons (maillon faible : bruit OCR) par **similarité d'embeddings** (`nomic-embed-text`,
  repli TF-IDF char) → nom canonique par groupe. Démo : `notebooks/05d_normalisation_noms.ipynb`
  (510→484 noms ; embeddings fusionnent FR↔EN « LED Bulb E27 » ≈ « Ampoule LED E27 », là où
  TF-IDF échoue). Pré-traitement (cleaning/ingestion), hors boucle d'affichage.

## Justification des choix de modèles

> Pourquoi **`qwen2.5vl:7b`** (OCR vision) et **`qwen3`** (extraction + classification), via Ollama.

- **Local plutôt que cloud** (GPT-4o, Claude…) : **confidentialité** (un ticket = donnée
  personnelle - achats, lieux, dates - jamais envoyée à une API tierce), **coût nul** et
  **reproductibilité** (aucune clé, pipeline rejouable). Trade-off assumé : un modèle cloud lirait
  sans doute un peu mieux, mais au prix de la confidentialité et de la gratuité.
- **`qwen2.5vl:7b` pour l'OCR** - choix **validé par la mesure** (étape 2b) : CER médian
  **0,75 → 0,12** vs Tesseract (÷6). Taille 7B = compromis qualité / GPU local.
- **`qwen3` pour l'extraction/classification** - few-shot **F1 0,81** sur les montants (vs règles
  0,59) et **0,75** catégorie en classification (vs TF-IDF 0,37). Limite documentée : `think=False`
  nécessaire (sinon réponses vides).
- **Architecture en 2 modèles** (vision → texte) **volontaire** : rend chaque étape mesurable
  (CER puis F1). Le bout-en-bout (VLM seul : image → champs) reste une variante non mesurée.
- **Limites honnêtes** : choix initial = « ce qui était installé » *puis* validé empiriquement ;
  pas de comparatif à armes égales avec d'autres modèles open (ex. `llama3.2-vision`) ni avec le
  bout-en-bout - ce serait la prochaine amélioration pour blinder le choix.

## Pipeline de bout en bout

Les composants retenus (OCR vision + extraction few-shot) sont consolidés dans
**`src/pipeline.py`** - c'est l'entrée unique qui sera utilisée par l'app (étape 4+) :

```
process(image) :  image ─[qwen2.5vl]→ texte OCR ─[qwen3 few-shot]→ montants + articles
   → { total_price, subtotal_price, tax_price, menu:[{nm,cnt,price}...], ocr_text, ocr_anomaly }
```

Démo : `python src/pipeline.py --n 3` (nécessite `ollama serve` + `qwen2.5vl:7b` et `qwen3`).

## Mise en route (collaborateur)

Après `git clone`/`git pull`, le dépôt contient **tout le code + toutes les données
synthétiques** (`data/tickets/`, labels, résultats). Il reste à reconstruire l'environnement,
la config et la base (quelques commandes). CORD se télécharge tout seul au 1er usage.

### 1. Environnement Python
```powershell
python -m venv venv_expense_assistant
.\venv_expense_assistant\Scripts\activate       # (Linux/macOS : source venv_expense_assistant/bin/activate)
pip install -r requirements.txt
```

### 2. Configuration
```powershell
copy .env.example .env      # puis remplir : OLLAMA_MODEL=qwen3  et  TESSERACT_CMD=<chemin tesseract.exe>
```

### 3. Base de données (régénérée depuis les données versionnées, SANS Ollama)
```powershell
python src/build_db.py      # crée data/expenses.db : 260 tickets / 924 articles (synthétique + CORD)
```
→ Suffisant pour **lire les données et travailler sur la base**.

### 4. Pour (re)lancer OCR / extraction / classification - outils externes
- **Tesseract** (OCR baseline) : `winget install -e --id UB-Mannheim.TesseractOCR`
- **Ollama** + modèles :
  ```powershell
  ollama pull qwen2.5vl:7b    # OCR vision
  ollama pull qwen3           # extraction / classification
  ollama serve                # démarrer le serveur
  ```
- **CORD** : rien à faire - `datasets.load_dataset("naver-clova-ix/cord-v2")` le télécharge
  (cache HuggingFace) au 1er lancement des notebooks.

### 5. Tests
Tests unitaires de la couche déterministe (nettoyage/validation + schéma SQLite), sans Ollama :
```powershell
pip install pytest        # déjà dans requirements.txt
pytest                    # 23 tests (tests/test_cleaning.py, tests/test_db.py)
```

### Ce qui n'est PAS dans le dépôt (normal)
`venv_expense_assistant/`, `.env` (secrets), `data/expenses.db` (régénérée), le dataset CORD
(téléchargé), et les supports de cours `IA_Gen/` `NLP/`.
