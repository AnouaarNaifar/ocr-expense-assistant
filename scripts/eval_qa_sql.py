"""Évaluation du Q&A text-to-SQL : EXECUTION ACCURACY.

Pour chaque question, on compare le RÉSULTAT de la requête générée par qwen3 au résultat d'une
requête de RÉFÉRENCE (écrite et vérifiée à la main). On compare les VALEURS (pas le texte SQL :
plusieurs requêtes correctes existent). Métrique = part des questions au bon résultat.

Nécessite Ollama (qwen3). Usage : python scripts/eval_qa_sql.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import qa  # noqa: E402

# (question, SQL de référence -> une valeur scalaire attendue)
GOLD = [
    ("Combien j'ai dépensé en Alimentation au total ?",
     "SELECT SUM(li.prix)/1000.0 FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.groupe='Alimentation'"),
    ("Quelle est ma dépense totale en Transport ?",
     "SELECT SUM(li.prix)/1000.0 FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.groupe='Transport'"),
    ("Combien ai-je dépensé en Santé ?",
     "SELECT SUM(li.prix)/1000.0 FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.groupe='Santé'"),
    ("Combien pour les Loisirs ?",
     "SELECT SUM(li.prix)/1000.0 FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.groupe='Loisirs'"),
    ("Quelle est ma dépense totale, tous articles confondus ?",
     "SELECT SUM(prix)/1000.0 FROM line_item"),
    ("Combien de tickets au total ?",
     "SELECT COUNT(*) FROM ticket"),
    ("Combien de tickets ai-je en 2026 ?",
     "SELECT COUNT(*) FROM ticket WHERE date>='2026-01-01' AND date<='2026-12-31'"),
    ("Combien de tickets en 2025 ?",
     "SELECT COUNT(*) FROM ticket WHERE date>='2025-01-01' AND date<='2025-12-31'"),
    ("Combien d'articles y a-t-il au total ?",
     "SELECT COUNT(*) FROM line_item"),
    ("Combien ai-je dépensé en carburant ?",
     "SELECT SUM(li.prix)/1000.0 FROM line_item li JOIN categorie c ON li.categorie_id=c.id WHERE c.nom='carburant'"),
]


def scalaire(df):
    """1re valeur numérique de la 1re ligne d'un DataFrame, sinon None."""
    if df is None or len(df) == 0:
        return None
    for v in df.iloc[0].tolist():
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def correct(pred, gold):
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= max(0.5, 0.01 * abs(gold))  # tol : comptages (0.5) ou sommes (1%)


def main():
    ok = 0
    print(f"{'question':<48}{'attendu':>12}{'obtenu':>12}  OK")
    details = []
    for q, ref in GOLD:
        gold = scalaire(qa.executer(ref))
        try:
            cats, _ = qa.categories_pertinentes(q)
            sql = qa.generer_sql(q, cats)
            pred = scalaire(qa.executer(sql)) if qa.sql_lecture_seule(sql) else None
        except Exception:
            sql, pred = None, None
        bon = correct(pred, gold)
        ok += bon
        g = f"{gold:.3f}" if gold is not None else "—"
        p = f"{pred:.3f}" if pred is not None else "—"
        print(f"{q[:46]:<48}{g:>12}{p:>12}  {'OK' if bon else 'X'}")
        details.append((q, gold, pred, bon, sql))

    n = len(GOLD)
    print(f"\nExecution accuracy : {ok}/{n} = {ok/n:.0%}")
    rate = [d for d in details if not d[3]]
    if rate:
        print("\nÉchecs (SQL généré) :")
        for q, g, p, _, sql in rate:
            print(f"  - {q}\n    attendu {g} / obtenu {p}\n    SQL: {sql}")


if __name__ == "__main__":
    main()
