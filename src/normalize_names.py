"""Normalisation des noms d'articles par EMBEDDINGS (étape 5 - amélioration).

Le nom d'article est le maillon faible (bruit OCR : « CAFE MOULU 250G » vs « café moulu »).
On regroupe les quasi-doublons par similarité sémantique d'embeddings (repli TF-IDF char),
et on choisit un nom CANONIQUE par groupe -> moins de bruit pour les rapports et la classification.

Réutilise l'infra embeddings du Q&A (`qa._embeddings`, modèle `nomic-embed-text`).

Usage :  python src/normalize_names.py [seuil]
"""
import sqlite3
import sys

import numpy as np

import reports as R
from qa import _embeddings   # (textes) -> (embeddings, methode) ; lève si Ollama indispo


def charger_noms(db_path=None):
    """(nom, nombre d'occurrences) pour chaque nom d'article distinct de la base."""
    db = db_path or R.DB_PATH
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute(
            "SELECT nom, COUNT(*) FROM line_item WHERE nom IS NOT NULL "
            "GROUP BY nom ORDER BY COUNT(*) DESC"
        ).fetchall()
    finally:
        con.close()


def _tfidf(noms):
    from sklearn.feature_extraction.text import TfidfVectorizer
    V = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(noms)
    return V.transform(noms).toarray(), "tfidf"


def _vecteurs(noms, lot=200, methode="auto"):
    """Matrice de vecteurs NORMALISÉS + nom de la méthode.

    `methode` : 'auto' (embeddings sinon repli TF-IDF), 'embeddings' (force) ou 'tfidf' (force).
    Les embeddings sont calculés PAR LOTS (Ollama limite la taille d'un appel).
    """
    if methode == "tfidf":
        M, meth = _tfidf(noms)
    else:
        try:
            vecs, meth = [], None
            for i in range(0, len(noms), lot):
                emb, meth = _embeddings(noms[i:i + lot])
                vecs.extend(emb)
            M = np.array(vecs, dtype=float)
        except Exception:
            if methode == "embeddings":
                raise
            M, meth = _tfidf(noms)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9), meth


def normaliser(noms_counts, seuil=0.82, methode="auto"):
    """Regroupe les noms proches (cosinus >= seuil). Tête de groupe = le plus fréquent.

    `methode` : 'auto' | 'embeddings' | 'tfidf'.
    Retourne (mapping {nom -> nom_canonique}, groupes [(canon, [membres...])], methode).
    """
    noms = [n for n, _ in noms_counts]
    counts = dict(noms_counts)
    M, meth = _vecteurs(noms, methode=methode)
    ordre = sorted(range(len(noms)), key=lambda i: -counts[noms[i]])   # fréquents d'abord

    assigned = [-1] * len(noms)
    groupes = []
    for i in ordre:
        if assigned[i] != -1:
            continue
        gid = len(groupes)
        assigned[i] = gid
        membres = [i]
        sims = M @ M[i]
        for j in ordre:
            if assigned[j] == -1 and sims[j] >= seuil:
                assigned[j] = gid
                membres.append(j)
        groupes.append(membres)

    mapping, sortie = {}, []
    for membres in groupes:
        canon = max((noms[k] for k in membres), key=lambda n: (counts[n], -len(n)))
        sortie.append((canon, [noms[k] for k in membres]))
        for k in membres:
            mapping[noms[k]] = canon
    return mapping, sortie, meth


if __name__ == "__main__":
    seuil = float(sys.argv[1]) if len(sys.argv) > 1 else 0.82
    nc = charger_noms()
    mapping, groupes, meth = normaliser(nc, seuil)
    fusionnes = [g for g in groupes if len(g[1]) > 1]
    print(f"méthode : {meth}  |  seuil : {seuil}")
    print(f"noms distincts : {len(nc)}  ->  {len(groupes)} groupes "
          f"(-{len(nc) - len(groupes)}, soit -{(1 - len(groupes)/len(nc))*100:.0f}%)")
    print(f"groupes fusionnés (>1 nom) : {len(fusionnes)}\n")
    print("Exemples de fusions (canonique <- variantes) :")
    for canon, membres in sorted(fusionnes, key=lambda g: -len(g[1]))[:15]:
        autres = [m for m in membres if m != canon]
        print(f"  {canon!r} <- {autres}")
