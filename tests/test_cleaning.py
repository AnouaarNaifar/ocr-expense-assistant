"""Tests de la couche de nettoyage/validation (src/cleaning.py).

Porte unique avant insertion en base : pur Python, déterministe (aucun LLM, aucune I/O),
donc testable unitairement. On couvre les briques critiques :
normalisation numérique, conversion monétaire -> millimes TND, nettoyage du nom,
dérivation/validation d'un article, cohérence d'un ticket.
"""
from cleaning import (
    to_int, to_qty, vers_tnd, nettoyer_nom,
    clean_article, check_ticket, joindre,
)


# --------------------------------------------------------------------------- #
# Normalisation numérique
# --------------------------------------------------------------------------- #
def test_to_int_retire_les_separateurs():
    assert to_int("44,000") == 44000      # séparateur de milliers/décimales ignoré
    assert to_int("80.90") == 8090        # c'est la devise qui porte l'échelle, pas le point
    assert to_int("1 234") == 1234


def test_to_int_cas_vides():
    assert to_int(None) is None
    assert to_int("") is None
    assert to_int("abc") is None          # aucun chiffre -> None


def test_to_qty():
    assert to_qty("2.000") == 2.0
    assert to_qty("1") == 1.0
    assert to_qty("1,5") == 1.5           # virgule -> point
    assert to_qty(None) is None
    assert to_qty("x") is None            # non convertible -> None


# --------------------------------------------------------------------------- #
# Conversion monétaire -> millimes TND (cœur de la base unifiée)
# --------------------------------------------------------------------------- #
def test_vers_tnd_tnd_est_identite():
    # TND a 3 décimales et un taux de 1 : 44000 millimes restent 44000 millimes.
    assert vers_tnd(44000, "TND") == 44000


def test_vers_tnd_eur():
    # 6282 (centimes EUR) = 62.82 EUR ; 62.82 * 3.40 * 1000 -> 213588 millimes TND.
    assert vers_tnd(6282, "EUR") == 213588


def test_vers_tnd_idr_zero_decimale():
    # IDR a 0 décimale : 60000 IDR = 60000 ; * 0.0002 * 1000 -> 12000 millimes TND.
    assert vers_tnd(60000, "IDR") == 12000


def test_vers_tnd_devise_inconnue_neutralisee():
    assert vers_tnd(1000, "XYZ") == 0     # taux par défaut 0 -> montant neutralisé
    assert vers_tnd(None, "EUR") is None


# --------------------------------------------------------------------------- #
# Nettoyage du nom d'article
# --------------------------------------------------------------------------- #
def test_nettoyer_nom_retire_tag_et_bascule_quantite():
    it = nettoyer_nom({"nm": "[REG] 1 EGG TART"})
    assert it["nm"] == "EGG TART"
    assert it["cnt"] == "1"               # quantité en tête basculée dans cnt


def test_nettoyer_nom_retire_code_produit():
    it = nettoyer_nom({"nm": "0571-1854 MILK"})
    assert it["nm"] == "MILK"


def test_nettoyer_nom_laisse_le_conditionnement_final():
    # D2 : un « xN » en fin de nom est un conditionnement, pas une quantité -> intact.
    it = nettoyer_nom({"nm": "OEUFS x12"})
    assert it["nm"] == "OEUFS x12"


def test_nettoyer_nom_non_string():
    assert nettoyer_nom({"nm": None}) == {"nm": None}


# --------------------------------------------------------------------------- #
# Nettoyage/validation d'un article complet
# --------------------------------------------------------------------------- #
def test_clean_article_derive_le_prix_unitaire():
    champs, flags = clean_article({"nm": "Lait", "price": "44000", "cnt": "2"})
    assert champs["prix"] == 44000
    assert champs["quantite"] == 2.0
    assert champs["prix_unitaire"] == 22000   # dérivé = prix / quantité
    assert "prix_unit_derive" in flags


def test_clean_article_prix_seul_suppose_quantite_1():
    champs, flags = clean_article({"nm": "Café", "price": "3000"})
    assert champs["quantite"] == 1.0
    assert champs["prix_unitaire"] == 3000
    assert "qte_supposee" in flags


def test_clean_article_signale_incoherence_de_prix():
    # P, U, Q tous présents mais P != U*Q au-delà de la tolérance -> signalé (non corrigé).
    _, flags = clean_article({"nm": "X", "price": "100", "unitprice": "30", "cnt": "2"})
    assert "incoherence_prix" in flags


def test_clean_article_nom_manquant():
    _, flags = clean_article({"price": "1000"})
    assert "nom_manquant" in flags


def test_clean_article_categorie_autre():
    _, flags = clean_article({"nm": "frais divers", "price": "1000"}, categorie_nom="Autre")
    assert "ligne_non_produit" in flags


# --------------------------------------------------------------------------- #
# Cohérence au niveau ticket
# --------------------------------------------------------------------------- #
def test_check_ticket_coherent_sans_drapeau():
    # subtotal + tax == total et somme des lignes == subtotal -> aucun drapeau.
    assert check_ticket(total=110, subtotal=100, tax=10, somme_lignes=100, n_lignes=2) == []


def test_check_ticket_total_incoherent():
    flags = check_ticket(total=110, subtotal=100, tax=10, somme_lignes=200, n_lignes=2)
    assert "total_incoherent" in flags


def test_check_ticket_vide():
    assert check_ticket(total=100, subtotal=None, tax=None, somme_lignes=None, n_lignes=0) \
        == ["ticket_vide"]


# --------------------------------------------------------------------------- #
# Sérialisation des drapeaux
# --------------------------------------------------------------------------- #
def test_joindre():
    assert joindre([]) is None
    assert joindre(["a", "b"]) == "a;b"
