# Couverture du programme (IA Générative + NLP) par le projet

Mise en correspondance entre les **supports de cours** (`IA_Gen/`, `NLP/`) et ce que le
**projet** traite déjà, prévoit, ou pourrait ajouter.

**Légende :** ✅ traité · 🟡 partiel / implicite · 🔜 prévu (étapes 4-6) · ❌ non couvert · ➕ opportunité

---

## 1. NLP — chapitre par chapitre

| Chapitre | Thème | Statut | Où dans le projet |
|---|---|---|---|
| Ch 1 | Introduction au NLP, histoire | 🟡 | NLP appliqué tout le long (pas la théorie) |
| Ch 2 | Prétraitement du texte | ✅ | normalisation texte (CER/WER), parsing, nettoyage OCR |
| Ch 2 | Représentations **BoW / TF-IDF** | ❌ | — → ➕ classification des catégories |
| Ch 2 | **Embeddings** (word2vec/GloVe) | ❌ | — → ➕ similarité des noms d'articles |
| Ch 3 | Modèles de séquence (n-grammes, RNN, Seq2Seq) | ❌ | on saute aux Transformers pré-entraînés |
| Ch 4 | **Attention / Transformer** | 🟡 | utilisé *via* qwen (Transformer) mais non implémenté |
| Ch 5 | **Transfer learning / embeddings contextuels (BERT)** | 🟡 | on **utilise** des modèles pré-entraînés (transfert en inférence) ; pas de fine-tuning |
| TP 1 | Classification **TF-IDF + LogReg** / embeddings | ❌ | — → ➕ **forte** opportunité (catégories, étape 4) |
| TP 2 | **NER avec SpaCy** | ❌ | — → ➕ **forte** opportunité (extraction = NER) |

---

## 2. IA Générative — chapitre par chapitre

| Chapitre | Thème | Statut | Où dans le projet |
|---|---|---|---|
| Ch 1 | Intro IA Gen & LLMs | ✅ | cœur du projet (LLMs génératifs) |
| Ch 2 | Anatomie d'un LLM / architecture | 🟡 | utilisé, non disséqué |
| Ch 2 | Cycle de vie (pré-entraînement, fine-tuning) | 🟡 | on **utilise** des modèles déjà entraînés |
| Ch 2 | **Évaluation des LLMs** | ✅ | CER/WER (OCR vision), F1 (extraction) |
| Ch 2 | **Limites des LLMs** | ✅ | hallucination/boucles, garde-fous (`num_predict`, `repeat_penalty`), `think=False`, détecteur d'anomalie |
| Ch 3 | **Prompt engineering** (zero/few-shot) | ✅ | comparaison règles / zero-shot / few-shot + tuning |
| Ch 3 | **Fine-tuning** | ❌ | 0 entraînement (que de l'inférence) |
| Ch 3 | **Multimodal** | 🟡 | OCR **vision** `qwen2.5vl` (image→texte) ; pas de RAG multimodal |
| Ch 3 | **RAG** (basic → advanced → graph → agentic) | ❌ | — → ➕ opportunité pour le Q&A (étape 5) |

---

## 3. Déjà traité (points forts à valoriser dans le rapport)

- **Prompt engineering** (IA Gen Ch 3) : comparaison **règles vs zero-shot vs few-shot**, réglage du prompt, `think=False`. Résultats chiffrés (F1).
- **Évaluation des modèles** (IA Gen Ch 2) : **CER/WER** pour l'OCR, **F1 par champ** pour l'extraction.
- **Limites des LLMs** (IA Gen Ch 2) : illustration concrète (boucles de répétition, garde-fous, détecteur d'anomalie) — très apprécié en soutenance.
- **Multimodalité** (IA Gen Ch 3) : OCR par modèle **vision-langage** (`qwen2.5vl`).
- **Prétraitement NLP** (NLP Ch 2) : normalisation, parsing, nettoyage du texte OCR.

## 4. Prévu — étapes 4 à 6

- **Classification des catégories** (étape 4) : incarne **NLP Ch 2 / TP 1** (TF-IDF, embeddings) **et/ou** un LLM.
- **Q&A** (étape 5, texte→SQL) : **prompt engineering** ; peut incarner **RAG** (IA Gen Ch 3).
- **Prévision** (étape 6) : séries temporelles → **tangentiel** au programme (ni NLP ni IA Gen à proprement parler).

## 5. Manquant / non couvert

- **NLP** : BoW/TF-IDF, embeddings (word2vec/GloVe), modèles de séquence (RNN/Seq2Seq), implémentation Transformer, **NER SpaCy**.
- **IA Gen** : **fine-tuning**, **RAG** sous toutes ses formes.
- (Hors-programme assumé : la prévision temporelle.)

---

## 6. Recommandations d'inclusion (priorisées)

> But : maximiser la couverture du cours **sans dénaturer le projet**, en branchant ces
> briques sur des besoins **réels** du pipeline.

### 🥇 P1 — Classification des catégories en 2 approches (NLP TP 1 + IA Gen Ch 3)
À l'étape 4, classer les articles en catégories avec **deux** méthodes comparées :
- **classique entraînée** : **TF-IDF + régression logistique** (exactement le TP 1) → introduit le **seul modèle entraîné** du projet (**train/val**, cf. articles étiquetés ~150/50) ;
- **générative** : classification par **LLM** (prompt).
→ Couvre NLP (représentations + classification) **et** IA Gen (prompt), avec une **comparaison chiffrée**.

### 🥈 P2 — Extraction vue comme du NER (NLP TP 2)
Ajouter une **baseline NER SpaCy** (entités : montant, date, commerçant, articles) comparée à
l'extraction LLM (même F1). → Couvre directement le **TP 2** et enrichit le benchmark d'extraction.

### 🥉 P3 — RAG pour le Q&A (IA Gen Ch 3)
Pour l'étape 5, au lieu d'un simple texte→SQL, un **RAG** : récupérer les tickets/montants
pertinents puis générer la réponse. → Couvre le gros morceau **RAG** du cours IA Gen.

### P4 — Embeddings pour les noms d'articles (NLP Ch 2)
Le **nom d'article** était le maillon faible de l'extraction (bruit OCR). Des **embeddings**
(word2vec/GloVe/SpaCy) pour regrouper/normaliser les libellés similaires → couvre les
embeddings **et** améliore l'extraction articles + la classification.

### P5 — Documentation ciblée (coût quasi nul)
Expliciter dans le rapport que prompt engineering, évaluation et limites des LLMs sont
**déjà** couverts (ce sont des attendus forts d'IA Gen Ch 2-3).

---

## 7. Verdict

Le projet couvre **très bien le volet IA Générative appliqué** (LLM, prompt, évaluation,
limites, multimodal) et le **prétraitement NLP**. Les **manques** sont surtout les **méthodes
NLP classiques** (TF-IDF, embeddings, NER) et deux gros thèmes IA Gen (**fine-tuning**, **RAG**).
Les recommandations **P1 (classification TF-IDF/LLM)** et **P2 (NER SpaCy)** sont les plus
rentables : elles se branchent sur l'étape 4 **déjà en cours**, couvrent les 2 TP, et ajoutent
la dimension *modèle entraîné* qui manque aujourd'hui.
