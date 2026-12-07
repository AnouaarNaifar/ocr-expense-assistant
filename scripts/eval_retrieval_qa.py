"""Évaluation de la RÉCUPÉRATION du Q&A (RAG) : embeddings vs TF-IDF.

On compare, sur un jeu de questions dont la sous-catégorie cible est connue, la capacité de
chaque méthode à remonter la bonne sous-catégorie en tête. Métriques : Recall@1/@3/@5 et MRR
(Mean Reciprocal Rank). Nécessite Ollama + `nomic-embed-text` pour la ligne « embeddings ».

Usage : python scripts/eval_retrieval_qa.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qa import categories_pertinentes  # noqa: E402

# Question en langage naturel -> sous-catégorie attendue (vérité terrain).
GOLD = [
    ("faire le plein d'essence pour la voiture", "carburant"),
    ("j'ai acheté une baguette et des croissants", "boulangerie"),
    ("une pizza au restaurant ce soir", "restaurant"),
    ("un café au bar", "café"),
    ("billet de train pour Tunis", "train"),
    ("consultation chez le docteur", "médecin"),
    ("acheter des médicaments à la pharmacie", "pharmacie"),
    ("une place de cinéma", "cinéma"),
    ("une course en taxi", "taxi"),
    ("de la viande et du poisson frais", "viande et poisson"),
    ("des légumes et des fruits", "fruits et légumes"),
    ("des croquettes pour le chat", "animalerie"),
    ("une nouvelle robe d'été", "robe"),
    ("abonnement à la salle de sport", "sport"),
    ("du shampoing et du savon", "hygiène"),
    ("une nuit à l'hôtel", "hôtel"),
]


def rang_cible(question, cible, methode):
    """Position (1-indexée) de la sous-catégorie cible dans le classement, sinon None."""
    tops, _ = categories_pertinentes(question, k=45, methode=methode)
    noms = [sc for sc, _ in tops]
    return noms.index(cible) + 1 if cible in noms else None


def evaluer(methode):
    rangs = [rang_cible(q, c, methode) for q, c in GOLD]
    n = len(rangs)
    r1 = sum(1 for r in rangs if r == 1) / n
    r3 = sum(1 for r in rangs if r and r <= 3) / n
    r5 = sum(1 for r in rangs if r and r <= 5) / n
    mrr = sum((1 / r) for r in rangs if r) / n
    return r1, r3, r5, mrr, rangs


if __name__ == "__main__":
    print(f"Jeu d'évaluation : {len(GOLD)} questions\n")
    print(f"{'méthode':<12}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}")
    resultats = {}
    for m in ("tfidf", "embeddings"):
        try:
            r1, r3, r5, mrr, rangs = evaluer(m)
            resultats[m] = (r1, r3, r5, mrr)
            print(f"{m:<12}{r1:>7.2f}{r3:>7.2f}{r5:>7.2f}{mrr:>7.2f}")
        except Exception as e:
            print(f"{m:<12}  indisponible ({str(e)[:50]})")

    if "embeddings" in resultats and "tfidf" in resultats:
        meilleur = max(resultats, key=lambda k: resultats[k][3])  # par MRR
        print(f"\n=> Meilleure méthode (MRR) : {meilleur}")
        # Détail par question (rang sous chaque méthode)
        print(f"\n{'question':<42}{'cible':<20}{'tfidf':>6}{'embed':>7}")
        for (q, c) in GOLD:
            rt = rang_cible(q, c, "tfidf")
            re = rang_cible(q, c, "embeddings")
            print(f"{q[:40]:<42}{c:<20}{str(rt):>6}{str(re):>7}")
