# Concepts du pipeline : lecture (OCR) vs extraction

Document de référence du projet. Clarifie **deux étapes qu'on confond souvent** - lire un
ticket et en extraire les champs utiles - leur **ordre**, et les **deux architectures**
possibles.

---

## 1. Lecture (OCR) vs Extraction

Ce sont **deux étapes différentes**, avec des entrées, des sorties et des buts distincts.

| | **Lecture = OCR** (étape 2) | **Extraction** (étape 3) |
|---|---|---|
| Entrée | une **image** de ticket | du **texte** |
| Sortie | du **texte brut** (tout, en vrac) | des **champs structurés** (JSON) |
| Question | « quels caractères sont écrits ? » | « quelle info utile, et où la ranger ? » |
| Ne fait pas | ne comprend rien, transcrit tout | ne lit pas l'image, part du texte |
| Mesure | **CER / WER** (voir `metriques_cer_wer.md`) | **F1 par champ** |
| Outil retenu | `qwen2.5vl` (modèle vision) | `qwen3` en few-shot |

**En une phrase :** la **lecture** transcrit (bêtement, tout) ; l'**extraction** comprend et
range (juste l'utile).

### Exemple concret

Ticket :
```
SUPERMARCHE ABC
TICKET CP   60.000
TAX          5.455
TOTAL       60.000
```

- **Lecture (OCR)** → texte brut : `SUPERMARCHE ABC TICKET CP 60.000 TAX 5.455 TOTAL 60.000`
- **Extraction** → champs : `{"total_price": "60.000", "subtotal_price": null, "tax_price": "5.455"}`

### Analogie

- Lecture = **recopier** le ticket à la main (on transcrit tout).
- Extraction = **remplir un formulaire** à partir de cette copie (« Total : ___ », « Taxe : ___ »).

---

## 2. L'ordre : lecture d'abord, extraction ensuite

On ne peut pas structurer un texte qu'on n'a pas encore lu. L'ordre est donc **toujours** :

```
image ──[OCR / qwen2.5vl]──► texte brut ──[extraction / qwen3]──► {champs JSON}
         étape 2 (CER/WER)                   étape 3 (F1 par champ)
```

Chaque flèche a **sa propre mesure** : CER/WER pour juger la lecture, F1 pour juger
l'extraction. C'est ce découpage qui permet de savoir **où** une erreur se produit.

---

## 3. Deux architectures possibles

Un modèle **vision-langage** (`qwen2.5vl`) sait à la fois *lire* et *comprendre* une image.
On peut donc concevoir le pipeline de deux façons :

```
A - en 2 étapes (retenu) :   image ─qwen2.5vl→ texte ─qwen3→ champs
B - bout-en-bout (1 étape) :  image ───────qwen2.5vl───────→ champs
```

| | **A - 2 étapes (OCR → LLM)** | **B - 1 étape (VLM bout-en-bout)** |
|---|---|---|
| Simplicité | ❌ deux maillons | ✅ un seul appel |
| Précision potentielle | ⚠️ l'erreur OCR se propage | ✅ pas de perte texte intermédiaire |
| **Mesurabilité** | ✅ CER/WER **puis** F1 → on sait où ça casse | ❌ boîte noire : lecture ou compréhension ? |
| Explicabilité / debug | ✅ chaque brique isolée | ❌ difficile |
| Modularité | ✅ changer l'OCR ou le LLM séparément | ❌ tout ou rien |
| Met en valeur le NLP | ✅ l'étape LLM est explicite | partiellement |

**Choix du projet : architecture A (2 étapes).** Plus mesurable (deux métriques claires) et
plus pédagogique - elle met en évidence le cœur NLP/génératif. L'architecture B reste une
**variante à comparer** (sur le même F1), pas le pipeline principal.

---

## 4. Résultats obtenus (pour situer)

- **Lecture (étape 2b)** : OCR vision `qwen2.5vl`, CER médian ≈ 0,12 (vs 0,75 pour Tesseract).
- **Extraction (étape 3)** : `qwen3`, F1 macro - règles 0,59 < zero-shot 0,77 < **few-shot 0,81**.

> Détail des métriques : voir [`metriques_cer_wer.md`](metriques_cer_wer.md). Détail des
> étapes : voir [`JOURNAL.md`](JOURNAL.md).
