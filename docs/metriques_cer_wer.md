# Mesurer la qualité d'un OCR : CER et WER

Document de référence du projet. Explique **ce que mesurent** le CER et le WER,
**comment ils se calculent**, et **comment les interpréter** dans le contexte de nos
tickets CORD.

---

## 1. L'idée de base : comparer deux textes

Tesseract regarde une **image** de ticket et produit du **texte**. Pour juger s'il a bien
lu, on compare ce texte à la **vérité terrain** (le texte réellement écrit sur le ticket,
reconstruit depuis `valid_line`).

- **Référence** (*ground truth*) : ce qui est vraiment écrit → la « bonne réponse ».
- **Hypothèse** : ce que Tesseract a lu → la réponse à évaluer.

> On mesure l'**écart** entre hypothèse et référence : plus il est petit, meilleur est l'OCR.

---

## 2. Le principe commun : la distance d'édition

CER et WER reposent tous les deux sur la **distance de Levenshtein** = le **nombre minimal
d'opérations** pour transformer l'hypothèse en référence. Trois opérations possibles :

| Opération | Symbole | Exemple |
|---|---|---|
| **Substitution** | S | lire `0` au lieu de `O` |
| **Insertion** | I | l'OCR ajoute un caractère/mot en trop |
| **Suppression** | D | l'OCR a oublié un caractère/mot |

La métrique est ce nombre d'opérations **rapporté à la taille de la référence** :

$$\text{Taux d'erreur} = \frac{S + I + D}{N_{\text{référence}}}$$

La seule différence entre CER et WER : **l'unité comptée** (caractères ou mots).

---

## 3. CER - *Character Error Rate* (erreur par **caractère**)

$$CER = \frac{S + I + D \ (\text{en caractères})}{\text{nombre de caractères de la référence}}$$

### Exemple simple

- Référence : `TOTAL` → **5 caractères**
- OCR lit : `T0TAL` (le `O` lu comme `0`)
- 1 substitution → **CER = 1 / 5 = 0,20** (20 %)

### Exemple avec les 3 opérations

- Référence : `TOTAL` (5 caractères)
- OCR lit : `T0TL` → un `0` à la place du `O` (**S**) **et** le `A` manquant (**D**)
- Opérations : 1 S + 0 I + 1 D = 2 → **CER = 2 / 5 = 0,40** (40 %)

---

## 4. WER - *Word Error Rate* (erreur par **mot**)

Même formule, mais on compte des **mots entiers**.

$$WER = \frac{S + I + D \ (\text{en mots})}{\text{nombre de mots de la référence}}$$

### Exemple

- Référence : `TICKET CP 60.000` → **3 mots**
- OCR lit : `TICKET CP 6O.OOO` (le prix mal lu)
- 1 mot faux → **WER = 1 / 3 = 0,33** (33 %)

> ⚠️ Un mot est faux **dès qu'un seul** de ses caractères est faux. `6O.OOO` ≠ `60.000`
> → le mot entier compte comme une erreur, même si 4 caractères sur 6 sont bons.

---

## 5. Comment interpréter les valeurs (l'échelle)

C'est un **taux** : 0 = parfait, 1 = 100 % d'erreur. **Il peut dépasser 1** si l'OCR
ajoute beaucoup de texte parasite (les insertions dépassent la taille de la référence).

```
0 ─────────── 0,1 ────────── 0,3 ────────── 0,7 ────────── 1 ──────► ∞
parfait      très bon       dégradé         mauvais      aléatoire   OCR qui
(0 %)        (10 %)         (30 %)          (70 %)       (100 %)     invente du texte
```

| Valeur | Signification |
|---|---|
| **0** | lecture parfaite |
| **0,01 – 0,05** | excellent (qualité document propre) |
| **0,10** | bon : ~1 unité sur 10 fausse |
| **0,30** | déjà difficile à exploiter |
| **0,70** | mauvais : ~7 unités sur 10 à corriger |
| **> 1** | l'OCR produit plus de bruit que de texte utile |

### Repères du métier (pour situer)

| Contexte | CER typique |
|---|---|
| Scan propre (livre, PDF net) | 0,01 – 0,03 |
| Document correct | 0,05 – 0,10 |
| Tickets de caisse (petits, thermiques) **avec prétraitement** | 0,15 – 0,40 |

---

## 6. CER ou WER : lequel regarder ?

| | **CER** (caractères) | **WER** (mots) |
|---|---|---|
| Granularité | fine | grossière |
| Une lettre ratée dans un long mot | impact faible | mot entier faux |
| Mesure surtout | la **qualité brute** de lecture | l'**impact pratique** |
| Quand le privilégier | comparer des OCR entre eux | savoir si le texte est *exploitable* |

**Pour nos tickets :** un prix avec **une seule** erreur (`6O.OOO`) est inutilisable
→ le **WER** reflète mieux ce qui nous importe, mais on suit **les deux** (le CER montre
les progrès fins, ex. après prétraitement d'image).

---

## 7. Comment on le calcule en pratique

On utilise la librairie **`jiwer`** :

```python
import jiwer
cer = jiwer.cer(reference, hypothese)   # taux d'erreur caractère
wer = jiwer.wer(reference, hypothese)   # taux d'erreur mot
```

### Normalisation préalable (important)

Avant de comparer, on **normalise** les deux textes pour ne pas compter de **fausses**
erreurs (casse, espaces, sauts de ligne) :

```python
import re
def normalize(s):
    s = s.lower()                 # majuscules/minuscules ignorées
    s = re.sub(r"\s+", " ", s)    # espaces/sauts de ligne compressés
    return s.strip()
```

Sans ça, `TOTAL` vs `total` compterait 5 erreurs alors que la lecture est juste.

---

## 8. Limites à garder en tête

- **L'ordre compte** (surtout pour le WER) : si l'OCR lit les bons mots mais dans un ordre
  différent de `valid_line`, le score se dégrade - ce n'est pas toujours une « vraie »
  erreur de lecture.
- **Séparateurs** : `60,000` vs `60.000` est compté faux, même si le chiffre est le bon.
- **Texte parasite** : un bloc de bruit (`eee tury,`) gonfle le CER via des insertions.

> Ces points expliquent pourquoi un CER élevé ne veut pas toujours dire « OCR aveugle » :
> il faut **lire les exemples**, pas seulement le chiffre moyen.

---

## 9. Application au projet (étape 2)

- **Référence** : texte reconstruit depuis `valid_line` (tout le texte du ticket).
- **Hypothèse** : sortie de Tesseract (`lang="eng"`).
- **Résultats** : détaillés par ticket dans `data/ocr/ocr_tesseract_test_100.jsonl`,
  résumé (moyennes/médianes) dans `data/ocr/ocr_tesseract_test_100_summary.json`.
- Le CER/WER sert ici à **justifier l'étape 3** : montrer qu'un OCR brut est bruité, donc
  qu'un LLM d'extraction est nécessaire pour récupérer des champs fiables.
