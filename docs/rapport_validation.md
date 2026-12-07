# Rapport de validation - Assistant intelligent de gestion des dépenses

**Projet** : OCR + LLM + IA générative appliqués à la gestion de dépenses
**Cadre** : IA générative + NLP (ENETCOM - 3IDSD)
**Auteurs** : Majd Ayadi - Anouaar Naifar
**Dépôt** : `ocr-expense-assistant`
**Date** : décembre 2026

---

## 1. Objectif

### 1.1 Contexte et problème

La gestion des dépenses d'un foyer repose sur des **tickets de caisse** : des documents courts,
hétérogènes (langues, devises, mises en page), souvent photographiés et vite perdus. Suivre ses dépenses à
la main est fastidieux et source d'erreurs. Le projet construit un **assistant** qui transforme la
**photo d'un ticket** en **données structurées exploitables** (montants, articles, catégories),
puis en **rapports de dépenses** interactifs.

La chaîne de traitement est :

```
ticket (image) → OCR → extraction JSON (LLM) → base de données → rapports / Q&A / prévision
```

### 1.2 Objectifs fonctionnels

1. **Lire** le texte d'un ticket à partir de son image (OCR).
2. **Extraire** les informations utiles (total, sous-total, taxe, liste d'articles) sous forme
   structurée (JSON), de manière robuste au bruit de lecture.
3. **Catégoriser** chaque article selon une taxonomie de dépenses (6 catégories / 45 sous-catégories).
4. **Stocker** le tout dans une base unifiée, avec traçabilité de la provenance des données.
5. **Restituer** des **rapports de dépenses** filtrables (par période, catégorie, sous-catégorie),
   avec export **PDF** et **ajout de nouveaux tickets** par l'utilisateur.

### 1.3 Positionnement par rapport au cours

- **IA générative** : OCR par modèle **vision-langage** (multimodal), **extraction par
  prompt engineering** (zero-shot / few-shot), **classification générative** par LLM, **RAG +
  embeddings** et **text-to-SQL** pour le Q&A, mise en évidence concrète des **limites des LLM**
  (hallucinations, boucles, garde-fous) et de leur **évaluation** (CER/WER, F1, Recall@k, accuracy).
- **NLP** : prétraitement et normalisation de texte, représentation **TF-IDF** + classifieur
  entraîné (régression logistique) comme **baseline comparée** au LLM, **embeddings** (récupération).

La philosophie de validation est **« on ne retient que ce que la mesure justifie »** : chaque
choix (OCR, extraction, classifieur) est tranché par une métrique chiffrée face à une baseline.

### 1.4 Données

| Jeu | Rôle | Volume |
|---|---|---|
| **CORD v2** (`naver-clova-ix/cord-v2`, split test) | OCR + extraction (vérité terrain `gt_parse`) | 100 tickets |
| **Synthétique** (générateur courses « père de famille » ) | classification (catégories = vérité terrain) | 160 tickets / 673 articles |
| **Base unifiée** (après chargement) | rapports / dashboard | **260 tickets / 924 articles** |

CORD ne fournit **pas de catégories** ni de **dates** ; les catégories CORD sont donc **prédites**
par le classifieur, et les dates **synthétisées** (graine fixe). Toute donnée non réelle est
**étiquetée** (`source`, `cat_source`, `date_source`) - pour la traçabilité du projet.

---

## 2. Architecture

### 2.1 Vue d'ensemble

L'architecture sépare trois responsabilités : un **pipeline IA** (image → données), une **base de
données** (stockage + normalisation), et une **application** (rapports + interaction).

```mermaid
flowchart LR
    IMG[Image ticket] --> OCR[OCR vision<br/>qwen2.5vl]
    OCR --> EXT[Extraction few-shot<br/>qwen3]
    EXT --> CLS[Classification<br/>LLM qwen3]
    CLS --> CLEAN[Nettoyage / validation<br/>cleaning.py]
    CLEAN --> DB[(SQLite<br/>expenses.db)]
    DB --> APP[Dashboard Streamlit<br/>+ export PDF]
    subgraph Pipeline IA
      OCR
      EXT
      CLS
    end
```

### 2.2 Pipeline IA (le cœur génératif)

Architecture **en deux étapes**, choisie pour être **mesurable** :

1. **OCR vision** (`qwen2.5vl:7b`) : l'image est transcrite en texte brut. Des garde-fous
   (`num_predict`, `repeat_penalty`) et un **détecteur d'anomalie** traitent les cas où le modèle
   part en boucle de répétition (mode d'échec connu des LLM).
2. **Extraction** (`qwen3`, few-shot) : le texte OCR est transformé en JSON structuré
   (montants d'en-tête + liste d'articles). Sortie **contrainte par un schéma JSON** (Ollama
   structured output) et parsing robuste (retrait des `<think>…</think>`, isolation de l'objet
   JSON).
3. **Classification** (`qwen3`) : chaque article est classé dans une sous-catégorie à partir de
   son nom et des **définitions de la taxonomie** fournies au modèle.

Le pipeline est exposé par `src/pipeline.py : process(image)` - point d'entrée unique réutilisé
par l'application pour l'ajout d'un ticket.

### 2.3 Modèle de données

Base **SQLite** (`data/expenses.db`), **régénérable** depuis des sources versionnées
(`python src/build_db.py`, sans Ollama). Montants stockés en **entiers (millimes TND)** pour
éviter les erreurs de virgule flottante.

```mermaid
erDiagram
    user ||--o{ ticket : "possède"
    ticket ||--|{ line_item : "contient (ON DELETE CASCADE)"
    categorie |o--o{ line_item : "classe"
    user {
        int id PK
        string nom "NOT NULL"
        string profil "ex. père de famille"
    }
    categorie {
        int id PK
        string nom UK "sous-catégorie : boulangerie, carburant..."
        string groupe "catégorie (6) : Alimentation, Transport..."
        string definition "guide du classifieur LLM + RAG"
    }
    ticket {
        int id PK
        int user_id FK "-> user.id"
        string source "NOT NULL : cord / synthétique / upload"
        string ref "id d'origine (synth_000, receipt_042)"
        string magasin "commerçant (NULL pour CORD)"
        string date "ISO YYYY-MM-DD (indexé)"
        string date_source "CHECK reelle | synthetique"
        string devise "toujours TND (base normalisée)"
        string devise_origine "IDR, EUR, USD... (traçabilité)"
        int total "millimes TND"
        int subtotal "millimes TND (nullable)"
        int tax "millimes TND"
        string anomalie "drapeaux cleaning.py, NULL si OK"
    }
    line_item {
        int id PK
        int ticket_id FK "NOT NULL -> ticket.id"
        int categorie_id FK "-> categorie.id"
        string nom "libellé de l'article"
        real quantite
        int prix "total ligne, millimes TND (champ clé)"
        int prix_unitaire "millimes TND"
        string cat_source "CHECK synthetique | classifiee"
        string anomalie "drapeaux dérivation/validation"
    }
```

Points saillants :

- **Provenance étiquetée** : `source` (cord / synthétique / upload), `cat_source`
  (`synthetique` = vérité terrain, `classifiee` = prédite), `date_source` (`reelle` /
  `synthetique`).
- **Normalisation monétaire** : toutes les devises (TND/EUR/USD/GBP/MAD/IDR) converties en
  **millimes TND** à l'insertion (échelle = *minor units* **ISO 4217** + taux de change fixes),
  pour permettre des rapports **en montants** sur un jeu unifié. Devise d'origine conservée.
- **Intégrité** : clés étrangères (`ticket.user_id`, `line_item.ticket_id`,
  `line_item.categorie_id`), suppression en cascade des articles avec leur ticket, contraintes
  `CHECK` sur les champs de provenance, `UNIQUE` sur le nom de catégorie.
- **Index** orientés rapports : `ticket(date)`, `ticket(source)`, `ticket(user_id)`,
  `line_item(ticket_id)`, `line_item(categorie_id)` (agrégations par période / catégorie /
  utilisateur).

### 2.4 Couche de nettoyage / validation

`src/cleaning.py` est une **porte unique** par laquelle passe tout article avant insertion
(appelée par `build_db.py` et par l'ingestion de nouveaux tickets). Politique **unifiée** :

- **normaliser** les formats (montants, quantités, noms) ;
- **combler uniquement les valeurs manquantes** via l'invariant
  `prix = prix_unitaire × quantité`, **sans jamais écraser** une valeur présente (vérité terrain
  préservée - vérifié par test : 0 écrasement sur 673 articles) ;
- **signaler** les anomalies dans une colonne `anomalie` (prix ≤ 0, incohérences, ligne non
  produit, total de ticket incohérent…).

Cette couche prépare la **vérification des chiffres** du rapport.

### 2.5 Application

`app.py` (**Streamlit**), avec séparation calcul / affichage :

- `src/reports.py` : chargement + agrégations (pur pandas) ;
- `src/report_charts.py` : figures **matplotlib** (palette accessible validée), **partagées** par
  l'app et le PDF ;
- `src/report_pdf.py` : rapport **PDF** multi-pages ;
- `src/ingest.py` : ajout d'un ticket (image → pipeline → classification → base) ;
- `src/qa.py` : **Q&A** en langage naturel (voir 2.6).

Fonctions : **filtres** (période, catégories, sous-catégories en cascade) recalculant KPIs et
graphiques en direct ; **mise à jour automatique** à l'ajout d'un ticket (cache indexé sur la date
de modification de la base) ; **export PDF** du périmètre filtré ; **Q&A** en langage naturel.

### 2.6 Q&A en langage naturel (RAG + text-to-SQL)

L'utilisateur pose une question en français et obtient une réponse chiffrée. Pipeline (`src/qa.py`) :

1. **Récupération (RAG)** : les sous-catégories sémantiquement proches de la question sont
   retrouvées par **embeddings** (`nomic-embed-text` via Ollama), avec **repli TF-IDF** (sklearn)
   si aucun modèle d'embeddings ; le **schéma** de la base est injecté. C'est le contexte « récupéré ».
2. **Génération** : `qwen3` (few-shot) produit **une requête SQL `SELECT`**.
3. **Garde-fou** : `sql_lecture_seule` n'accepte **qu'un seul `SELECT`/`WITH`** sans mot-clé
   d'écriture, et l'exécution se fait sur une connexion **read-only** (`mode=ro`) - double sécurité
   contre un SQL dangereux généré par le LLM.
4. **Exécution** (`pandas.read_sql`) puis **réponse** reformulée en langage naturel par `qwen3`.

> Le **moteur de requêtes** est **SQLite** lui-même (pas de moteur à part). Le vocabulaire étant
> petit (45 sous-catégories), les **embeddings sont calculés à la volée en mémoire** (similarité
> cosinus) - pas de base vectorielle dédiée.

---

## 3. Choix de technologies

### 3.1 Panorama

| Besoin | Technologie retenue | Justification courte |
|---|---|---|
| Langage | **Python 3.12** | écosystème IA/NLP, notebooks |
| OCR baseline | **Tesseract 5.4** | référence classique, bruit mesurable (comparaison) |
| OCR vision | **qwen2.5vl:7b** (Ollama) | local, meilleur CER (voir §4) |
| Extraction / classification / Q&A | **qwen3** (Ollama) | local, raisonnement, bons F1 few-shot ; génère le SQL du Q&A |
| Embeddings (RAG) | **nomic-embed-text** (Ollama) | récupération sémantique du Q&A (repli TF-IDF) |
| Classifieur baseline / récup. repli | **scikit-learn** (TF-IDF + LogReg) | baseline NLP du cours ; repli de récupération |
| Base de données / moteur de requêtes | **SQLite** | léger, agrégations/jointures, exécute le SQL du Q&A (text-to-SQL) |
| Données | **HuggingFace `datasets`** | chargement reproductible de CORD |
| Dashboard | **Streamlit** | app interactive en Python, lecture live de la base |
| Graphiques / PDF | **matplotlib** | une base de code pour l'affichage **et** l'export |
| Config / secrets | **python-dotenv** | chemins et modèle hors du code (reproductibilité) |

### 3.2 Justification des modèles (local vs cloud, et les versions)

> **Pourquoi des modèles locaux `qwen` plutôt que des API cloud (GPT-4o, Claude…) ?**

- **Confidentialité** : un ticket est une **donnée personnelle** (achats, lieux, dates). Le
  traitement **en local** (Ollama) évite tout envoi à une API tierce - argument fort pour une app
  « foyer ».
- **Coût nul + reproductibilité** : aucune clé API, pipeline **rejouable** par quiconque.
- **Honnêteté** : un modèle cloud lirait probablement **un peu mieux** l'OCR ; le gain ne
  justifie pas la perte de confidentialité et de gratuité dans ce cadre. **Trade-off assumé.**

> **Pourquoi ces modèles précis ?** - décisions **validées par la mesure**, pas par principe.

- **`qwen2.5vl:7b` (OCR vision)** : CER médian **0,75 → 0,12** face à Tesseract (÷6). Taille 7B =
  compromis qualité / faisabilité GPU locale.
- **`qwen3` (extraction + classification)** : few-shot **F1 0,81** sur les montants (vs règles
  0,59) ; classification **catégorie F1 0,75** (vs TF-IDF 0,37).
  Limite documentée : `think=False`
  indispensable (sinon le modèle « raisonne » et renvoie des réponses vides).
- **Architecture en 2 modèles (vision → texte)** : **volontaire**, pour rendre **chaque étape
  mesurable** (CER puis F1). Le bout-en-bout (VLM seul : image → champs) reste une variante.

---

## 4. Validation (résultats chiffrés)

### 4.1 OCR - CER/WER (100 tickets CORD)

| Méthode | CER médian | WER médian |
|---|---|---|
| Tesseract (baseline) | 0,75 | 0,96 |
| **qwen2.5vl** | **0,12** | **0,21** |

→ L'OCR vision **divise le CER médian par ~6**. Sur les 32 tickets où Tesseract échoue totalement
(CER ≥ 1), la vision lit à CER médian **0,08**.

### 4.2 Extraction - F1 par champ (montants)

| Approche | total | subtotal | tax | **F1 macro** |
|---|---|---|---|---|
| Règles | 0,69 | 0,62 | 0,45 | 0,59 |
| Zero-shot | 0,86 | 0,80 | 0,64 | 0,77 |
| **Few-shot** | 0,90 | 0,84 | 0,68 | **0,81** |

Articles (liste) : few-shot **F1 prix 0,81**, quantité fiable (acc ~0,89).

### 4.3 Classification - LLM vs baseline entraînée

Évaluation **à noms disjoints** (aucun nom partagé train/test → pas de fuite de vocabulaire) :

| Modèle | sous-catégorie (F1 macro) | catégorie (F1 macro) |
|---|---|---|
| A - TF-IDF + LogReg (entraîné) | 0,14 | 0,37 |
| **B - LLM `qwen3`** (0 entraînement) | **0,42** | **0,75** |

→ Le TF-IDF **mémorise un vocabulaire fermé** et s'effondre sur des noms inédits ; le **LLM
généralise par le sens**. **B retenu** pour prédire les catégories de CORD.

### 4.4 Validation de la couche données

- **Normalisation monétaire** vérifiée (ex. 60 000 IDR → 12 TND) ; total unifié ≈ **53 692 TND**.
- **Vérité terrain préservée** : 0 écrasement de valeur présente sur 673 articles synthétiques.
- **Dashboard** validé par test automatisé (`streamlit AppTest`) : filtres et cascade
  fonctionnels, export PDF généré.

### 4.5 Q&A - récupération (RAG) et text-to-SQL

**Récupération (embeddings vs TF-IDF)** sur 16 questions à sous-catégorie cible connue
(`scripts/eval_retrieval_qa.py`) :

| Méthode | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| TF-IDF (lexical) | 0,75 | 0,88 | 0,88 | 0,82 |
| **embeddings (`nomic-embed-text`)** | **0,81** | 0,88 | 0,88 | **0,84** |

→ Les **embeddings** gagnent, surtout sur les **synonymes** (« docteur » → *médecin* : rang **1**
vs **19** en TF-IDF). Retenus comme méthode principale ; TF-IDF conservé en **repli**.

**Text-to-SQL (execution accuracy)** sur 10 questions dont la réponse est connue via une requête
de référence vérifiée - on compare les **valeurs**, pas le texte SQL (`scripts/eval_qa_sql.py`) :

| Métrique | Résultat |
|---|---|
| **Execution accuracy** | **10 / 10 = 100 %** |

Jeu volontairement **clair** (questions d'agrégation non ambiguës) : mesure la fiabilité sur le
cœur des usages. Démo exécutée (avec sorties) : `notebooks/05b_qa_rag.ipynb`.

---

## 5. Limites et perspectives

- **Dates/catégories CORD synthétisées ou prédites** → étiquetées, hors métriques officielles.
- **Taux de change fixes** → comparaisons inter-devises **indicatives**, non comptables.
- **Q&A** : l'évaluation text-to-SQL (100 %) porte sur un **jeu de questions claires** ; les
  formulations ambiguës ou multi-critères restent à éprouver. La récupération par embeddings n'est
  pas parfaite : ex. « croquettes pour le chat » devrait pointer vers *animalerie*, mais les
  embeddings la classent loin (là où TF-IDF la trouve) — une **limite** sur certaines questions.
  (Le repli TF-IDF, lui, ne sert qu'en **l'absence** de modèle d'embeddings, pas question par question.)
- **Pistes NLP** supplémentaires : **NER** (SpaCy) comme baseline d'extraction, **embeddings**
  pour normaliser les noms d'articles (le maillon faible de l'extraction).

---

## 6. Conclusion

Le projet livre une **chaîne complète et validée** : de la **photo d'un ticket** à un **dashboard
de dépenses** filtrable avec export PDF **et un Q&A en langage naturel**. Les choix techniques sont
**justifiés par la mesure** (CER, F1, Recall@k/MRR, execution accuracy) et par des contraintes
réelles (confidentialité, coût, reproductibilité). Le volet **IA générative** est au cœur du
système - OCR **multimodal**, extraction et classification par **LLM**, **prompt engineering**,
**RAG + embeddings** (Q&A), illustration des **limites des LLM** - complété par une **baseline NLP
classique** (TF-IDF) qui en chiffre l'apport à chaque étape. Les pistes restantes (NER, embeddings
pour la normalisation des noms d'articles) élargiraient encore la couverture des concepts du cours.
