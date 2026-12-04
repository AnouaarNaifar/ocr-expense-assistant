"""Classifieur de catégories d'articles (étape 4).

Entrée  : nom d'article (texte libre, bruité, bilingue FR/EN).
Sortie  : sous_categorie (fine, 29 classes présentes) -> poste déduit via la taxonomie.

Deux modèles comparés dans le notebook 04 :
    A (ce module) : TF-IDF (char_wb 3-5 + mots 1-2) + Régression logistique  [ENTRAÎNÉ]
    B             : LLM qwen3 few-shot + définitions taxonomie               [0 entraînement]

Données d'entraînement : articles étiquetés du dataset synthétique unifié
(data/tickets/ground_truth.json). CORD n'a PAS de vraie catégorie -> on y APPLIQUE
seulement le modèle (pas d'éval chiffrée sur CORD).

Usage :
    from classifier import charger_articles, split_stratifie, construire_modele
    X, y_sous, y_poste, meta = charger_articles()
    (Xtr, Xte, ytr, yte) = split_stratifie(X, y_sous)
    clf = construire_modele().fit(Xtr, ytr)
"""
import json
import unicodedata
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                      StratifiedGroupKFold, train_test_split)
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
TICKETS_GT = ROOT / "data" / "tickets" / "ground_truth.json"
TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))

# sous_categorie (nom fin) -> poste (groupe) : déduction du niveau grossier
SOUS_TO_POSTE = {nom: grp for grp, cats in TAXO.items() for nom in cats}
SEED = 42


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def charger_articles(gt_path: Path = TICKETS_GT, dedupe_courses=False):
    """Lit les articles étiquetés du dataset synthétique unifié.

    `dedupe_courses` (défaut False) : le générateur de courses réutilise un lexique
    fermé (34 noms répétés). On NE déduplique PLUS par défaut : la fuite de vocabulaire
    est entièrement gérée à l'évaluation par le split à noms disjoints (cv_noms_disjoints),
    qui garantit qu'aucun nom n'est à la fois en train et en test — sans jeter de données.
    Le flag reste pour illustrer l'alternative « dédup » dans le notebook 04.

    Retourne (X, y_sous, y_poste, meta) où :
      X        : liste des noms d'articles (str)
      y_sous   : liste des sous-catégories (cible fine)
      y_poste  : liste des postes (cible grossière, déduite)
      meta     : liste de dicts {source, magasin} (contexte, non utilisé comme feature)
    """
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    X, y_sous, y_poste, meta = [], [], [], []
    vus_courses = set()
    for e in data:
        src = e.get("source")
        for it in e["gt_parse"].get("menu", []):
            nom = (it.get("nm") or "").strip()
            sous = it.get("sous_categorie")
            if not nom or not sous:
                continue
            if dedupe_courses and src == "courses":
                if nom in vus_courses:          # 1 seul exemplaire par nom de courses
                    continue
                vus_courses.add(nom)
            X.append(nom)
            y_sous.append(sous)
            y_poste.append(it.get("categorie") or SOUS_TO_POSTE.get(sous, "Vêtements & divers"))
            meta.append({"source": src, "magasin": e.get("magasin")})
    return X, y_sous, y_poste, meta


def split_stratifie(X, y, test_size=0.2, seed=SEED):
    """Split train/test stratifié classique (peut laisser fuir un nom des 2 côtés)."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def split_noms_disjoints(X, y, test_size=0.25, seed=SEED):
    """Split train/test où le GROUPE = le nom d'article : un nom ne peut PAS être à la
    fois en train et en test (pas de fuite de vocabulaire). Renvoie (idx_train, idx_test).
    Sert au face-à-face A vs B sur un même jeu de test figé.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(X, y, groups=X))


def cv_noms_disjoints(n_splits=5):
    """Validation croisée à noms disjoints, stratifiée si possible.

    StratifiedGroupKFold : aucun nom partagé entre folds (anti-fuite) ET classes
    réparties au mieux. Repli sur GroupKFold si une classe a trop peu de groupes.
    À utiliser avec cross_val_predict(..., cv=cv, groups=X) (groups = les noms).
    """
    try:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    except Exception:
        return GroupKFold(n_splits=n_splits)


# --------------------------------------------------------------------------- #
# Modèle A : TF-IDF (char + mots) + LogReg
# --------------------------------------------------------------------------- #
def construire_modele():
    """Pipeline sklearn : union de 2 TF-IDF (char_wb 3-5 + mots 1-2) -> LogReg.

    - char_wb(3-5)  : robuste au bruit OCR, au bilingue et aux noms courts
                      (sous-chaînes, bornées aux mots).
    - mots(1-2)     : capte les mots/bigrammes discriminants ("eau minerale", "cable usb").
    - LogReg        : classif linéaire interprétable, class_weight='balanced'
                      pour compenser le fort déséquilibre (Alimentation 52 %).
    """
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, lowercase=True, strip_accents="unicode")),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 min_df=2, lowercase=True, strip_accents="unicode")),
    ])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                             C=10.0, random_state=SEED)
    return Pipeline([("feats", feats), ("clf", clf)])


def poste_depuis_sous(y_sous):
    """Déduit les postes à partir de sous-catégories prédites (niveau grossier)."""
    return [SOUS_TO_POSTE.get(s, "Vêtements & divers") for s in y_sous]


# --------------------------------------------------------------------------- #
# Inspection rapide (exécuté directement : stats du jeu, sans entraînement)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    X, y_sous, y_poste, meta = charger_articles()
    print(f"articles étiquetés : {len(X)}")
    print(f"sous-catégories    : {len(set(y_sous))} classes")
    print(f"postes             : {len(set(y_poste))} classes")
    rares = {k: v for k, v in Counter(y_sous).items() if v < 5}
    print(f"classes < 5 articles : {rares or 'aucune'}")
