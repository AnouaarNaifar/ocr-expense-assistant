"""Test du schéma SQLite (src/db.py) : la base se crée avec les 4 tables attendues.

On crée la base dans un fichier temporaire (fixture pytest `tmp_path`), sans toucher
à data/expenses.db.
"""
from db import create_db, _tables


def test_create_db_cree_les_quatre_tables(tmp_path):
    chemin = create_db(tmp_path / "test.db")
    assert chemin.exists()
    tables = _tables(chemin)
    # les 4 tables métier doivent exister (SQLite ajoute aussi sqlite_sequence
    # à cause de l'AUTOINCREMENT -> on teste l'inclusion, pas l'égalité)
    assert {"user", "categorie", "ticket", "line_item"} <= set(tables)


def test_line_item_a_les_colonnes_cles(tmp_path):
    tables = _tables(create_db(tmp_path / "test.db"))
    colonnes = {nom for nom, _type in tables["line_item"]}
    # champs clés utilisés par cleaning.py / les rapports
    for attendu in {"prix", "prix_unitaire", "quantite", "categorie_id", "cat_source"}:
        assert attendu in colonnes


def test_create_db_reset_regenere(tmp_path):
    p = tmp_path / "test.db"
    create_db(p)
    # --reset doit recréer sans erreur même si le fichier existe déjà
    chemin = create_db(p, reset=True)
    assert {"user", "categorie", "ticket", "line_item"} <= set(_tables(chemin))
