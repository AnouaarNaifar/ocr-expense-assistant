# Journal de bord

## Étape 5 - Normalisation des noms d'articles par embeddings (07/12/2026)

**Problème.** Le **nom d'article** est le maillon faible (bruit OCR, bilingue, variantes) :
« LED Bulb E27 » vs « Ampoule LED E27 », « Cable HDMI 2.1 1,5m » vs « HDMI 2.1 Cable 1.5m ».
Ces quasi-doublons fragmentent les rapports et brouillent la classification.

**Solution (`src/normalize_names.py`).** Regrouper les noms par **similarité d'embeddings**
(`nomic-embed-text`, réutilisé du Q&A) : clustering glouton (seuil cosinus 0,86), **nom canonique**
= le plus fréquent du groupe. **Repli TF-IDF char** si pas de modèle d'embeddings.

**Résultats (sur les 510 noms distincts de la base).**
- **510 → 484 groupes** (seuil 0,86) ; **21 fusions** (embeddings) vs **15** (TF-IDF).
- Les embeddings fusionnent ce que TF-IDF (surface) manque : **FR↔EN** (`LED Bulb E27` ≈
  `Ampoule LED E27` : embeddings oui, TF-IDF non), **mots réordonnés**, **orthographe**
  (`Vitamine C` ≈ `Vitamin C`).
- **Limite honnête** : fausses fusions sur distinctions fines (`Adult 1st cl.` vs `2nd cl.`,
  `Mantau 2 pcs` vs `3 pcs`) → compromis du seuil.

**Bug résolu.** `ollama.embed` plafonne le **nombre d'entrées par appel** (300 OK, 510 non) →
on découpe en **lots de 200**. (N'affecte pas le Q&A, qui n'embedde que ~46 textes par appel.)

**Intégration.** Pré-traitement à la frontière **cleaning/ingestion** (sur `line_item.nom`),
**hors de la boucle d'affichage** du dashboard (qui reste rapide et sans Ollama). Démo exécutée :
`notebooks/05d_normalisation_noms.ipynb`. Couvre **embeddings** (NLP Ch2) sur un besoin réel.

## Étape 5 - Q&A en langage naturel : RAG + text-to-SQL (06/12/2026)

**Objectif :** compléter l'étape 5 par un **Q&A** - poser une question en français et obtenir une
réponse chiffrée sur les dépenses. Choix orienté **couverture du cours** : c'est un **RAG** (gros
manque IA Gen) avec un étage **embeddings** (NLP Ch2). Code : `src/qa.py`, onglet dans `app.py`.

**Pipeline (`src/qa.py`) :**
1. **Récupération (RAG)** : sous-catégories sémantiquement proches de la question, via
   **embeddings Ollama** (`nomic-embed-text` si présent) avec **repli TF-IDF** (sklearn) - + le
   **schéma** de la base injecté. C'est le contexte « récupéré ».
2. **Génération** : `qwen3` (few-shot) produit **une requête SQL SELECT** (prompt engineering).
3. **Garde-fou** : `sql_lecture_seule` n'accepte qu'**un seul SELECT/WITH** sans mot-clé
   d'écriture ; exécution sur une connexion **read-only** (`file:…?mode=ro`). Double sécurité.
4. **Exécution** : `pandas.read_sql` -> DataFrame.
5. **Réponse** : `qwen3` reformule le résultat en langage naturel.

**Décisions / pourquoi :**
- **Text-to-SQL** plutôt que RAG pur sur le texte des tickets : les questions de dépenses sont
  **quantitatives** (sommes, comptages) -> SQL est l'outil juste. Le **RAG/embeddings** sert à
  **ancrer** le vocabulaire (« essence/voiture » -> sous-catégorie `carburant`) et à cadrer le SQL.
- **Repli TF-IDF** : la récupération fonctionne même sans modèle d'embeddings installé (dégradé
  mais robuste). Pour la vraie démo embeddings : `ollama pull nomic-embed-text`.
- **Sûreté** : jamais d'écriture possible (garde-fou + connexion read-only) - illustre la gestion
  des risques d'un LLM qui génère du code.

**Vérifié (parties déterministes, sans LLM) :** garde-fou (rejette DROP/DELETE/UPDATE/INSERT et
les requêtes multiples), exécution read-only (totaux par catégorie identiques au dashboard),
récupération RAG en repli TF-IDF (« voiture/essence » -> `carburant (Transport)` en tête). La
boucle LLM (génération SQL + réponse) nécessite Ollama lancé - testée à l'usage, comme l'ingestion.

**Environnement :** `matplotlib`, `streamlit`, `markdown` installés **dans le venv** (ils n'y
étaient pas) -> `streamlit run app.py` fonctionne désormais depuis le venv, qui a aussi `ollama`
(indispensable au Q&A et à l'ingestion).

**Mise à jour honnête (06/12/2026, plus tard).** À la rédaction ci-dessus, **aucun modèle
d'embeddings n'était installé** : le code *prévoyait* les embeddings, mais en pratique **seul le
repli TF-IDF tournait**. On a ensuite **réellement installé `nomic-embed-text`** et **mesuré** les
deux méthodes de récupération sur un jeu de 16 questions à cible connue (`scripts/eval_retrieval_qa.py`,
démo `notebooks/05b_qa_rag.ipynb`) :

| Récupération | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| TF-IDF (lexical) | 0,75 | 0,88 | 0,88 | 0,82 |
| **embeddings (nomic-embed-text)** | **0,81** | 0,88 | 0,88 | **0,84** |

-> **Embeddings retenus** comme méthode principale (gagne surtout sur les **synonymes** : « docteur »
-> *médecin* rang 1 vs 19 en TF-IDF), **TF-IDF conservé en repli**. Les embeddings ne sont pas
parfaits (« croquettes/chat » -> *animalerie* mal classé) : d'où l'intérêt du repli. C'est
maintenant un concept **réellement exercé et mesuré**, plus seulement proposé.

**Éval du text-to-SQL (execution accuracy).** `scripts/eval_qa_sql.py` : 10 questions dont la
réponse est connue via une requête de **référence** vérifiée ; on compare les **valeurs** du SQL
généré par qwen3 à la référence (pas le texte SQL). Résultat : **10/10 = 100 %** (sommes par
catégorie/sous-catégorie, dépense totale, comptages de tickets/articles par année). Honnête : jeu
**volontairement clair** (questions d'agrégation non ambiguës) -> mesure la fiabilité sur le cœur
des usages, pas sur des formulations pièges. Démo exécutée dans `notebooks/05b_qa_rag.ipynb`.

## Note transverse - Justification des choix de modèles (06/12/2026)

> Question de jury anticipée : pourquoi **`qwen2.5vl:7b`** (OCR vision) et **`qwen3`**
> (extraction + classification), via Ollama ? Synthèse des décisions déjà prises, chiffrées.

**Local plutôt que cloud (GPT-4o, Claude…).** Trois raisons :
- **Confidentialité** : un ticket = donnée personnelle (achats, lieux, dates) → traitement
  **en local**, jamais envoyé à une API tierce. Argument fort pour une app « père de famille ».
- **Coût nul + reproductibilité** : aucune clé API, pipeline rejouable par tout le monde.
- Honnêteté : un modèle cloud **lirait probablement mieux** l'OCR ; le gain ne justifie pas la
  perte de confidentialité/gratuité ici. Trade-off **assumé**.

**`qwen2.5vl:7b` (OCR) - validé par la mesure (étape 2b).** CER médian **0,75 (Tesseract) → 0,12**
(÷6) ; sur les 32 tickets où Tesseract échoue (CER≥1), la vision lit à CER 0,08. Taille **7B** =
compromis qualité / faisabilité GPU locale.

**`qwen3` (extraction + classification) - validé par la mesure (étapes 3/4).** Few-shot
**F1 macro 0,81** sur les montants (vs règles 0,59) ; classification **catégorie F1 0,75** (vs
TF-IDF 0,37). Limite **documentée** : `think=False` indispensable (sinon le modèle « pense » et
renvoie des réponses vides) - bonne illustration des limites des LLM (cours IA Gen Ch 2).

**Architecture en 2 modèles (vision → texte), volontaire.** Rend chaque étape **mesurable**
(CER puis F1) et met en valeur le cœur NLP. Le **bout-en-bout** (VLM seul : image → champs) reste
une **variante non mesurée**.

**Limites à assumer dans le rapport.** (1) Le choix initial = « ce qui était installé » (étape 0),
*puis* validé empiriquement - ordre pragmatique mais la validation existe. (2) **Pas de comparatif
à armes égales** avec d'autres modèles open (ex. `llama3.2-vision`, `minicpm-v`) ni avec le
bout-en-bout. → **Prochaine amélioration** pour blinder le choix : un petit benchmark CER/F1 d'une
ou deux alternatives.

## Étape 5 - Dashboard de dépenses interactif + export PDF (06/12/2026)

**Objectif :** un **rapport/dashboard unique** sur toute la base (tous les tickets = un seul jeu),
avec des graphiques **pilotés par filtres** qui se recalculent en direct, et un **export PDF**.

**Vocabulaire clarifié** (demande utilisateur) : *catégorie* = les 6 grandes catégories (notées
« poste » dans le code historique de l'étape 4)
(`categorie.groupe`) ; *sous-catégorie* = les 45 fines (`categorie.nom`). Renommé partout
(app + PDF + code interne), aucune ambiguïté « poste/catégorie ».

**Architecture (séparation calcul / affichage, réutilisable étape 6) :**
- `src/reports.py` - chargement + agrégations **pures pandas** (montants millimes → TND) :
  `charger`, `options`, `filtrer`, `kpis`, `par_mois`, `par_categorie`, `par_sous_categorie`,
  `top_articles`, `qualite`. Chaque agrégation prend le DataFrame **déjà filtré**.
- `src/report_charts.py` - figures **matplotlib**, palette catégorielle **validée** (skill
  *dataviz*, surface claire) : couleur **affectée à la catégorie dans un ordre fixe** (la même
  catégorie garde sa teinte partout). Une seule base de code **partagée app + PDF**.
- `src/report_pdf.py` - **PDF multi-pages** (page de garde : titre, période, filtres, 4 KPIs,
  note qualité/provenance ; puis les 4 graphiques). Renvoie des bytes → `st.download_button`.
- `app.py` - **Streamlit**. Sidebar : période + catégories + sous-catégories **en cascade**
  (seules celles des catégories choisies). KPIs + 4 graphiques + volet qualité + bouton PDF.

**Mise à jour « live » :** le cache (`st.cache_data`) est **indexé sur la date de modification de
`expenses.db`** → reconstruire la base (nouveau ticket) ou le bouton « Rafraîchir » régénère les
graphiques. Répond à l'exigence « les charts changent quand j'ajoute un ticket ».

**Graphiques :** dépense par mois (ligne), par catégorie (barres), top sous-catégories (barres
colorées par catégorie parente + légende), top articles. Conformes *dataviz* : marques fines,
grille discrète, labels directs, légende pour ≥ 2 séries, pas de double axe.

**Vérifié :** test automatisé `streamlit.testing.v1.AppTest` → 0 exception ; les filtres
recalculent (ex. « Loisirs » : 52 748 → 15 799 TND) ; cascade OK (Alimentation + Transport →
14 sous-catégories) ; PDF généré (52 Ko). Dépendances ajoutées : `pandas`, `matplotlib`,
`streamlit`. Démo : `notebooks/05_rapports.ipynb`.

**Dépenses (dépense = somme des prix d'articles)** : total unifié ≈ **52 748 TND** ;
par catégorie : Loisirs 15 799 > Alimentation 11 523 > Vêtements & divers 8 561 > Maison 8 023 >
Transport 6 928 > Santé 1 913.

**Reste (étape 5) :** le **Q&A** (question en langage naturel → SQL / RAG) - non encore fait ;
à décider si on le garde dans l'étape 5 ou on tague `etape-5` sur le seul dashboard.

## Étape 5 (préparation) - Base unifiée en une seule devise : TND (06/12/2026)

**Objectif :** l'étape 5 est un **rapport/dashboard interactif unique** où **tous les tickets
forment un seul jeu** (plus de découpage synthétique/CORD). Pour que les graphiques **en
montants** aient un sens, la base doit être dans **une seule devise** → normalisation en **TND**.

**Problème résolu - échelles hétérogènes.** `to_int` enlève tout sauf les chiffres, donc l'entier
stocké n'avait pas la même échelle selon la devise : `65,450` TND = 65 450 **millimes** (÷1000),
`62,82` EUR = 6 282 **centimes** (÷100), `60.000` IDR = 60 000 **rupiah** (÷1). Impossible de
sommer tel quel. **Clé** : le nombre de décimales est une propriété de la devise
(**minor units ISO 4217**) - c'est la devise, pas le séparateur, qui lève l'ambiguïté
(« 60.000 » IDR = 60 000, pas 60).

**Solution (`cleaning.vers_tnd`).** `entier / 10^décimales(devise)` → montant réel →
`× taux_de_change` → `× 1000` → **millimes TND** (entier unique).
- `DECIMALES = {TND:3, EUR:2, USD:2, GBP:2, MAD:2, IDR:0}` (ISO 4217).
- `RATE_TND` = taux **fixes approximatifs** (projet scolaire, pas de live) :
  EUR 3,40 · USD 3,10 · GBP 3,90 · MAD 0,31 · IDR 0,0002 · TND 1,0.

**Appliqué dans `build_db.py`** : montants ticket (total/subtotal/tax) ET lignes
(prix/prix_unitaire) convertis à l'insertion. `devise='TND'` partout ; **devise d'origine
conservée** dans la nouvelle colonne `ticket.devise_origine` (traçabilité).

**Vérifié :** devise = TND pour les 260 tickets ; cord_0 60 000 Rp → **12 000 millimes (12 TND)** ;
total unifié **≈ 53 692 TND** désormais sommable ; **anomalies inchangées** (clean_article valide
en unités natives *avant* conversion → aucun faux positif d'arrondi).

**Hypothèse / limite :** chaque montant porte le nb de décimales standard de sa devise (vrai pour
le générateur synthétique et CORD). Taux figés → les comparaisons inter-devises sont
**indicatives**, pas comptables. À signaler dans le rapport.

## Étape 4 - Couche de nettoyage/validation avant insertion (05/12/2026)

**Objectif :** une **porte unique** (`src/cleaning.py`) par laquelle passe tout article
**avant** d'entrer dans SQLite - appelée par `build_db.py` (CORD + synthétique) et, à
l'étape 5+, par `pipeline.py` (nouveaux tickets). Fixe les formats attendus et complète les
données incomplètes, sans jamais abîmer la vérité terrain.

**Décision clé - politique UNIQUE, pas de mode synthétique/CORD.** On a d'abord envisagé un
mode `valider` (synthétique) vs `reparer` (CORD). Abandonné : la sécurité qu'il apportait est
**déjà garantie par les règles** - la dérivation ne **comble que les NULL** et **n'écrase
jamais** une valeur présente cohérente. Le comportement « valider vs réparer » **émerge des
données** (no-op là où c'est complet, comblage là où ça manque). Plus simple et vérifiable.

**Règles (spéc complète en commentaire de `cleaning.py`) :**
- **A - normalisation** : montants → entier (plus petite unité), quantité → float, nom trimé.
- **B - dérivation** autour de l'**invariant `prix = prix_unitaire × quantité`** : on classe
  par ce qui est connu (jamais une inconnue déduite d'une autre inconnue → pas de cercle
  vicieux). Chaque champ calculé est **marqué** (`prix_unit_derive`, `qte_supposee`…).
- **C - validation** (signale, ne force pas) : prix ≤ 0, qté ≤ 0, incohérence prix (tolérance
  1 unité), prix unitaire suspect, nom manquant, ligne non-produit (catégorie « autre »).
- **D - nom** : réutilise `nettoyer_nom` (retire tag/code/qté **en tête**). **On NE traite PAS**
  « xN » en fin de nom (« OEUFS x12 » = conditionnement, pas quantité d'achat - vu dans les
  données) ; la quantité vient du champ `cnt`.
- **E - ticket** : Σ(lignes) vs subtotal, subtotal+tax vs total (tolérance **relative** 1 %,
  adaptée à l'IDR), ticket vide. Prépare la « vérification des chiffres » de l'étape 5.

**Persistance :** colonne **`anomalie TEXT`** ajoutée à `line_item` **et** `ticket` (drapeaux
séparés par « ; »), interrogeable en SQL (`WHERE anomalie LIKE '%incoherence_prix%'`).

**Refactor (règle D1, source unique) :** `to_int`/`to_qty` et `nettoyer_nom` **déplacés** vers
`cleaning.py` ; `build_db.py` et `pipeline.py` les importent de là. `cleaning.py` est **pur
Python** (zéro dépendance) → `build_db.py` reste exécutable **sans Ollama**.

**Résultats (après `python src/build_db.py`) :**
- `prix_unitaire` comblé : CORD **184→2** NULL, synthétique **265→0**.
- **Vérité terrain préservée** : test de non-régression → **0 écrasement** sur les 673 articles
  synthétiques, **0 nom modifié** (seuls des NULL comblés).
- Anomalies **réelles** confirmées par échantillon : sacs plastique à 0 (reçus indonésiens),
  arrondis au poids (0,75 kg : 1120 vs 1125), carburant. **64 tickets** `total_incoherent`.

**Reste (étape 5) :** exploiter la colonne `anomalie` dans les rapports (vérif des chiffres) +
Q&A (texte→SQL).

## Étape 4 - CORD en base : catégories classifiées + dates synthétisées (05/12/2026)

**Objectif :** clore l'étape 4 en appliquant le **modèle B (LLM)** aux articles de **CORD** et
en chargeant ces 100 tickets dans la base, avec provenance étiquetée.

**Fait :**
- **Classification de CORD par le modèle B** (déjà produite par `scripts/label_cord_categories.py`,
  cache versionné `data/eval/cord_gt_categorise.json`) : les 251 articles des 100 tickets CORD
  reçoivent une `sous_categorie` + `categorie` **prédites** par `qwen3`. Appel **par ticket entier**
  (le modèle voit toute la liste → déduit le type de commerce → bien moins d'« autre »).
- **Chargement en base** (`load_cord` dans `src/build_db.py`) : 100 tickets `source='cord'`,
  `devise='IDR'`, `cat_source='classifiee'`. 0 article sans catégorie ; **34/251 → « autre »**
  (lignes non-produit : promo, total…). Répartition cohérente avec CORD (restauration) :
  Alimentation 208, Vêtements & divers 37, reste marginal.
- **Dates CORD synthétisées** (`_dates_synthetiques`, seed=42) : CORD n'a **pas de date** →
  on en tire de façon **déterministe** sur la **même fenêtre que le synthétique**
  (2025-01-01 → 2026-11-30), étiquetées `date_source='synthetique'`. Nécessaire pour les
  rapports/prévision (étapes 5-6).
- **Base finale régénérable** (`python src/build_db.py`, sans Ollama) : **260 tickets / 924
  articles** = 160/673 synthétiques (`cat_source='synthetique'`, vérité terrain) + 100/251 CORD
  (`cat_source='classifiee'`, prédites).

**Décisions / pourquoi :**
- **Articles CORD = `gt_parse` (noms propres)**, pas la sortie OCR bruitée : on sépare le
  benchmark d'extraction (étape 3, mesuré en F1 sur CORD) de l'alimentation de la base. La
  classification porte donc sur des libellés fiables.
- **`cat_source='classifiee'` vs `'synthetique'`** reste la ligne de partage de la **table de
  provenance** : les catégories CORD sont des **prédictions**, pas une vérité terrain → jamais
  mélangées aux métriques officielles.
- Montants IDR via `to_int` (« 60.000 » → 60000) : entier en plus petite unité, devise tracée.

**Reste (étape 5) :** rapports de dépenses + vérification des chiffres (cohérence
subtotal/tax/total) + Q&A (texte→SQL, piste RAG).

**Tag :** `etape-4`

## Étape 4 - Classification des catégories (04/12/2026)

**Objectif :** premier modèle *entraîné* du projet - prédire la **catégorie de dépense** d'un
article à partir de son seul **nom**. Notebook `04_classification.ipynb`, code dans
`src/classifier.py` (modèle A) et `scripts/classify_llm.py` (modèle B).

**Jeu de données.** On traite les **673 articles étiquetés** de `data/tickets/` comme **un seul
corpus unifié** (plus de distinction courses / receipts_eval dans l'analyse ; la provenance
reste tracée dans les données). Cible fine = `sous_categorie` (29 classes), poste (6) déduit.

**Problème identifié - fuite de vocabulaire.** Beaucoup de noms se répètent (**282 noms uniques
sur 673**, ratio 0,42 ; « BAGUETTE » ×17…). Avec un **split aléatoire**, le même nom tombe en
train ET en test → le classifieur **mémorise** au lieu de généraliser → score illusoire (ex.
accuracy ≈ **1,0** sur les noms récurrents). C'est de la fuite de données.

**Parade retenue (Option 1).** Évaluation à **noms disjoints** (`StratifiedGroupKFold`, groupe =
le nom) : aucun nom partagé entre train et test, **sans jeter de données**. Préféré à la
déduplication (qui perd du signal et ne couvrait que les courses). L'**écart** entre split
standard et noms disjoints **mesure** la fuite.

**Déséquilibre des classes** (Alimentation 52 % ↔ parking 5 articles) géré à 3 niveaux :
`class_weight='balanced'` (modèle A), stratification au découpage, **F1 macro** comme métrique
reine (le LLM, lui, n'est pas affecté par le déséquilibre).

**Modèles comparés (même jeu de test à noms disjoints, n=156).**

| | sous-cat (29) F1 macro | poste (6) F1 macro |
|---|---|---|
| A - TF-IDF(char+mots)+LogReg (entraîné) | 0,135 | 0,372 |
| **B - LLM `qwen3` + définitions (0 entraînement)** | **0,420** | **0,754** |

Modèle A seul, validation croisée noms disjoints : F1 macro **0,243** (sous-cat) / **0,404**
(poste) vs **0,794** en split standard flatté.

**Conclusion.** TF-IDF **mémorise un vocabulaire fermé** et s'effondre sur des noms **inédits** ;
le **LLM généralise par le sens** et double le F1. → **Modèle B retenu pour prédire les
catégories de CORD** (noms indonésiens inconnus). A conservé comme **baseline de comparaison**
(indispensable pour chiffrer l'apport du LLM) et éventuel **cache** pour produits récurrents.

**Décisions :** évaluation honnête privilégiée sur chiffres flatteurs ; `scikit-learn==1.9.1`
ajouté ; résultats mis en cache dans `data/classification/` (le notebook relit sans relancer
le LLM). **Reste :** appliquer B aux articles CORD → base (`cat_source='classifiee'`).

**Correctif extraction (`src/pipeline.py`, suite PR #1).** La PR #1 (anti-swap `cnt`/`price`)
laissait quantités/codes produit dans `nm` (« 1 EGG TART ») → F1 nom+prix chutait (0,58 → 0,32).
Ajout de `_nettoyer_nom` (retire tag/code/quantité en tête, bascule la qté dans `cnt`) :
F1 nom+prix **0,58 → 0,62**, F1 prix **0,81 → 0,81** (préservé), anti-swap conservé.

## Étape 4 - Base SQLite + données (EN COURS, 02/12/2026)

**Objectif :** construire la base de l'application (stockage + rapports + Q&A + prévision)
et y charger les données, avec provenance étiquetée.

**Fait :**
- **Schéma SQLite** (`src/db.py`) - 4 tables : `user` (1) ─< `ticket` (N) ─< `line_item` (N)
  >─ (1) `categorie`. Montants en **entiers (millimes)** ; provenance via `source` /
  `date_source` / `cat_source` ; index pour les agrégations. Base `data/expenses.db`
  **régénérable** (gitignorée), script versionné.
- **Taxonomie** (`data/taxonomie.json`) : 45 sous-catégories fines regroupées en **6 catégories**
  (Alimentation, Maison, Transport, Santé, Loisirs, Vêtements & divers) + une **définition**
  par catégorie. Vue parent = agrégation par `groupe`.
- **Utilisateur** : profil unique « père de famille ».
- **Dataset unifié** `data/tickets/` : fusion des 2 lots synthétiques (courses 60 +
  receipts_eval 100) = **160 tickets / 673 articles**, **schéma unique** (catégories *baked*
  par article : `categorie`=groupe, `sous_categorie`=nom fin), images incluses (~21 Mo).
  Anciens dossiers consolidés/supprimés ; générateur préservé
  (`scripts/gen_tickets_courses.py`) ; fusion par `scripts/build_unified_dataset.py`.
- **Chargement** : `src/build_db.py` → un seul loader depuis `data/tickets/` → base 160/673,
  0 sans catégorie. `data/expenses.db` régénérable (gitignorée).

**Décisions :**
- **Taxonomie en français**, vocabulaire contrôlé ; catégories synthétiques = **vérité terrain**.
- **Architecture séparée** (actée) : **CORD = lecture (OCR) + extraction** (il a `gt_parse`
  mais pas de catégories) ; **synthétiques = classification** (seuls à avoir les vraies
  catégories). Les lots ne sont **pas fusionnés** : un **classifieur entraîné sur le
  synthétique** **prédira** ensuite les catégories de CORD (`cat_source='classifiee'`).
- Devise conservée mais non convertie ; montants en entiers (plus petite unité).
- `build_db.py` reconstruit tout depuis des sources **versionnées** (sans Ollama).

**Reste à faire (étape 4, DEMAIN) :**
- **Entraîner un classifieur de catégories** sur les articles étiquetés (160 synthétiques),
  split **train/test** : **TF-IDF + régression logistique** (NLP TP1, 1er modèle entraîné du
  projet) **vs LLM** (comparaison F1).
- Appliquer le classifieur à **CORD** → catégories prédites ; unifier *ensuite* si besoin.
- Date CORD : méthode à décider.

**Piste cours (`docs/couverture_cours.md`)** : ce classifieur couvre **NLP TP1 (TF-IDF)** ;
NER (TP2) et RAG (Q&A, étape 5) restent des pistes.

## Mise à jour du projet (02/12/2026)

> Décisions de cadrage pour l'étape 4 (base + synthétique + classification). Détail complet
> dans le **Claude Doc du projet** (onglets « Notes et questions » et « Tickets synthétiques
> de courses »). Les tickets synthétiques sont présents dans **`synthetic_receipts/`**
> (`gen_tickets.py`, `ground_truth.json`, `images/`, 6,6 Mo) ; la base SQLite reste à
> construire à l'étape 4.

- **Historique synthétique simplifié** : un seul profil, « père de famille » (graine fixée,
  tendance, saisonnalité, bruit, 12 à 24 mois). Plus de comparaison multi-profils. Les
  rapports passent de 9 à 6 (6 mois différents).
- **Tickets de courses synthétiques** : 60 images (`synth_000` à `synth_059`) générées par
  `gen_tickets.py` (graine 42), avec `ground_truth.json` au format `gt_parse` de CORD et,
  par article, la **catégorie**. Magasins fictifs, dates, prix en **TND écrits en millimes**
  (1,300 = 1300, compatible avec `to_int`). Totaux vérifiés.
- **Règles d'enrichissement des données :**
  1. Les **métriques officielles** (CER, WER, F1) restent calculées sur le **test de CORD uniquement**.
  2. Tout champ synthétique est **étiqueté** (`source = 'synthetique'` dans la base, `date_source`).
  3. **Reproductibilité** : graine fixe, logique de génération documentée.
  4. **Table de provenance** dans le rapport : quel champ est réel, synthétique ou classifié.
- Les tickets synthétiques **entrent dans la base SQLite** (démo, rapports, questions,
  prévision), **mais pas dans les mesures officielles**. Un tableau d'évaluation à part est
  possible, étiqueté synthétique.
- **Pas de nouveau split** : on garde les splits de CORD (800/100/100) ; les synthétiques
  forment un jeu séparé. Un split ne servirait que pour un **classifieur entraîné** à l'étape
  4, et porterait sur les articles étiquetés (150/50).
- **Couverture CORD** : surtout restauration et petit commerce indonésiens (IDR) →
  l'alimentaire doit être découpé finement dans la taxonomie de l'étape 4 ; **transport,
  santé, loisirs** ne peuvent venir que du **synthétique**.
- **Rappels déjà actés** : `src/pipeline.py` expose `process(image)` pour l'application
  (nouveaux tickets), les résultats des 100 tickets d'éval restent en cache ; **SQLite**
  plutôt que JSON direct (agrégations, jointures, texte→SQL).
- **À noter pour le rapport** : `train` (800) et `validation` (100) ne sont pas utilisés ;
  les exemples few-shot ont été écrits à la main ; le prompt a été réglé **sans** jeu de
  développement séparé.

## Étape 3b - Extraction des articles (menu) (29/11/2026)

**Objectif :** extension de l'étape 3 - extraire la **liste des articles** (`nm`, `cnt`,
`price`) depuis le texte OCR vision, pour enrichir les futurs rapports (analyse par article).
Notebook **séparé** (`03b_extraction_articles.ipynb`) pour ne pas mélanger les comparatifs.

**Tâches réalisées :**
- 3 approches (règles / zero-shot / few-shot `qwen3`) produisant une **liste** d'articles.
- **F1 de liste** par appariement multiset, en plusieurs vues : nom+prix, nom+qté+prix,
  prix seul, + **accuracy quantité** (sur articles déjà appariés).
- Sorties `data/extraction/articles_{zeroshot,fewshot}.jsonl` + `f1_articles_resume.json`.

**Résultats :**

| Approche | F1 nom+prix | F1 nom+qté+prix | F1 prix | acc qté |
|---|---|---|---|---|
| Règles | 0,44 | 0,41 | 0,59 | 0,92 |
| Zero-shot | 0,50 | 0,42 | 0,77 | 0,84 |
| **Few-shot** | **0,58** | **0,52** | **0,81** | 0,89 |

→ Few-shot gagne (comme pour l'en-tête). Le **prix** s'extrait bien (0,81) ; le **nom** est
le maillon faible (bruit OCR sur les libellés). La **quantité est fiable** (acc 0,84–0,92).

**Décisions / notes :**
- JSON imbriqué (liste) → parsing du 1er `{` au dernier `}` ; `num_predict=800` (listes longues).
- **F1 « prix seul »** = vue la plus pertinente pour l'analyse de dépenses (ce qui compte =
  les montants, pas le libellé exact).
- Exemples few-shot écrits à la main (hors test) → pas de fuite.

**Validations cochées :**
- [x] 3 approches implémentées, F1 de liste + accuracy quantité
- [x] résultats sauvegardés (`data/extraction/articles_*`)
- [x] few-shot identifié comme meilleure approche

**Tag :** `etape-3b`

## Étape 3 - Extraction des champs : règles / zero-shot / few-shot (27/11/2026)

**Objectif :** à partir du texte OCR vision (étape 2b), extraire 3 montants d'en-tête
(`total_price`, `subtotal_price`, `tax_price`) et comparer 3 approches, en F1 par champ
contre `gt_parse`.

**Tâches réalisées :**
- Notebook `03_extraction.ipynb` : chargement OCR vision + GT, normalisation des montants
  (chiffres seuls : `60.000` → `60000`), F1 par champ (TP/FP/FN).
- **Règles** (regex/mots-clés, sans LLM) ; **zero-shot** et **few-shot** avec `qwen3`.
- Sorties `data/extraction/extraction_{zeroshot,fewshot}.jsonl` + `f1_resume.json`.

**Résultats (F1) :**

| Approche | total | subtotal | tax | F1 macro |
|---|---|---|---|---|
| Règles | 0,69 | 0,62 | 0,45 | 0,59 |
| Zero-shot | 0,86 | 0,80 | 0,64 | 0,77 |
| **Few-shot** | **0,90** | **0,84** | **0,68** | **0,81** |

→ Amélioration monotone règles < zero-shot < **few-shot**. Les règles sont précises mais à
faible rappel (ex. total_price : P 0,98 / R 0,54). `tax_price` = champ le plus dur
(souvent absent/ambigu).

**Problèmes rencontrés / solutions :**
- `qwen3` est un modèle **à raisonnement** : par défaut il « pense » (`<think>`) et épuisait
  son budget de tokens → **réponse vide** en ~45 s. **Solution : `think=False`** dans l'appel
  Ollama → JSON direct en ~3 s. (`/no_think` dans le prompt ne marche pas sur cette version.)
- Parsing robuste : on retire `<think>…</think>` et on isole l'objet JSON par regex.

**Décisions retenues et pourquoi :**
- **Exemples few-shot écrits à la main** (hors jeu de test) → pas de fuite de données.
- **Comparaison des valeurs sur les chiffres seuls** → ne pas pénaliser `60.000` vs `60,000`.
- **Few-shot retenu** comme meilleure stratégie d'extraction pour la suite.

**Validations cochées :**
- [x] 3 approches implémentées et mesurées en F1 par champ
- [x] résultats sauvegardés (`data/extraction/`)
- [x] meilleure approche identifiée (few-shot, F1 macro 0,81)

**Tag :** `etape-3`

## Étape 2b - Comparaison OCR vision avec qwen2.5vl (26/11/2026)

**Objectif :** comparer l'OCR classique (Tesseract) à un OCR *vision-langage*
(`qwen2.5vl:7b` via Ollama) sur les mêmes 100 tickets, pour choisir la meilleure entrée
de l'étape 3.

**Tâches réalisées :**
- Script `scripts/run_qwenvl_ocr.py` : transcription des 100 tickets par `qwen2.5vl`,
  CER/WER vs `valid_line` → `data/ocr/ocr_qwenvl_test_100.jsonl` (+ résumé).
- Cellule comparative ajoutée au notebook (section 8) : lit les deux `.jsonl` et affiche
  le tableau Tesseract vs vision.

**Résultats (CER médian / WER médian) :**

| Méthode | CER méd | WER méd | CER moy |
|---|---|---|---|
| Tesseract | 0,75 | 0,96 | 0,72 |
| **qwen2.5vl** | **0,12** | **0,21** | 0,19 |

→ L'OCR vision **divise le CER médian par ~6** (gain 84 %). Sur les **32 tickets / 100** où
Tesseract échoue totalement (CER≥1), la vision lit à CER médian **0,08**. **Retenu comme
entrée de l'étape 3.**

**Problèmes rencontrés / solutions :**
- 3 tickets / 100 : le modèle part en **boucle de répétition** (une ligne `____` répétée
  des milliers de fois → 60 000 car, CER jusqu'à 543). Mode d'échec connu des LLM.
- **Garde-fou** : `num_predict=512` (plafond de tokens) + `repeat_penalty=1.3` dans le
  script → les 3 tickets reviennent à CER 0,2–0,7, 0 ticket CER>1.
- **Détecteur d'anomalie** (ceinture + bretelles) ajouté au script : `detect_anomaly()`
  repère une sortie cassée *sans GT* (vide, trop longue, caractère répété/dominant) et
  **relance** avec des garde-fous plus stricts ; anomalie persistante tracée dans le
  `.jsonl` (`anomaly`). Nécessaire en production (ticket sans vérité terrain, donc pas de
  CER possible). Validé : 0 anomalie sur les 100 sorties, attrape les cas synthétiques.
- **Leçon métrique** : la moyenne était écrasée par ces 3 outliers (CER moy 10,2) ; la
  **médiane** (0,12), robuste, donnait déjà le vrai niveau. On privilégie la médiane.

**Décisions retenues et pourquoi :**
- **Architecture en 2 étapes conservée** (OCR vision → LLM d'extraction) : plus mesurable
  (CER/WER puis F1) et met en valeur le cœur NLP. Le VLM bout-en-bout (image → champs)
  reste une **variante à comparer** à l'étape 3, pas le pipeline principal.

**Coût :** OCR vision ~30-60 s/ticket (local, GPU) → à générer une fois, puis relu depuis
le `.jsonl`. On ne relance pas la boucle vision dans le notebook.

**Tag :** `etape-2b`

## Étape 2 - OCR léger avec Tesseract (26/11/2026)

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

## Étape 1 - Exploration de CORD v2 (26/11/2026)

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
  de la donnée transformée - le nom `processed` aurait été trompeur.
- **Seed fixe (42)** : même sous-ensemble pour l'OCR (étape 2) et l'extraction (étape 3),
  comparaisons reproductibles.

**À noter :**
- Le split `test` ne faisant que 100 lignes, l'échantillon de 100 reprend tout le split ;
  la seed n'aura un effet de tri réel que sur un split plus grand.
- Cache HuggingFace : Parquet (format de transport, téléchargé) converti une fois en Arrow
  (format de travail, memory-mapping) - d'où l'étape « Generating split » au 1er run.
  - ✅ HuggingFace (le Hub) stocke / publie en Parquet. C'est le format standard sous lequel les datasets sont hébergés sur le serveur.
  - ✅ La librairie datasets travaille en Arrow. C'est son moteur interne : tout ce qu'elle te sert en mémoire (ds["test"][i]) s'appuie sur Arrow (memory-mapping).


**Validations cochées :**
- [x] CORD téléchargé et chargeable
- [x] structure comprise (splits, image, `ground_truth`/`gt_parse`)
- [x] échantillon de 100 tickets figé et sauvegardé
- [x] donnée brute hors git, récupérable via `load_dataset`

**Tag :** `etape-1`

## Étape 0 - Mise en place (25-26/11/2026)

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
