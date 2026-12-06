"""Nettoyage + validation des articles AVANT insertion en base (étape 4).

Porte unique par laquelle passe tout article avant d'entrer dans SQLite — appelée par
`build_db.py` (CORD + synthétique) ET par `pipeline.py` (nouveaux tickets, étape 5+).

POLITIQUE UNIQUE (pas de mode synthétique/CORD) :
    normaliser  ->  combler UNIQUEMENT les NULL via l'invariant
                        prix = prix_unitaire × quantité
                ->  NE JAMAIS écraser une valeur présente et cohérente
                ->  marquer les champs dérivés
                ->  signaler les anomalies
Le comportement « valider vs réparer » émerge des données : no-op là où c'est complet
(synthétique : quantité toujours présente), comblage là où ça manque (CORD).

Zéro dépendance externe (pur Python) : `build_db.py` reste exécutable SANS Ollama.
Les drapeaux (dérivation + anomalies) sont renvoyés en liste, stockés par l'appelant dans
la colonne `anomalie` (séparés par « ; »).
"""
import re

TOL = 1            # tolérance absolue sur l'invariant article (1 plus petite unité → arrondis)
TOL_TICKET = 0.01  # tolérance RELATIVE (1 %) sur les totaux de ticket (devises à grosses valeurs)


# --------------------------------------------------------------------------- #
# A1/A2 — Normalisation numérique
# --------------------------------------------------------------------------- #
def to_int(s):
    """Montant -> entier (plus petite unité). '44,000'->44000, '80.90'->8090."""
    if s is None:
        return None
    d = re.sub(r"\D", "", str(s))
    return int(d) if d else None


def to_qty(s):
    """Quantité -> float. '2.000'->2.0, '1'->1.0 ; virgule -> point."""
    if s is None:
        return None
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Normalisation monétaire -> TND (millimes). Toute la base dans UNE seule devise,
# pour des rapports unifiés (décision étape 5). Devise d'origine conservée à part.
# --------------------------------------------------------------------------- #
# Nombre de décimales par devise = « minor units » ISO 4217. Lève l'ambiguïté du
# séparateur ('60.000' IDR = 60 000, pas 60) : c'est la DEVISE qui décide l'échelle.
DECIMALES = {"TND": 3, "EUR": 2, "USD": 2, "GBP": 2, "MAD": 2, "IDR": 0}

# Taux de change FIXES et approximatifs (projet scolaire, pas de taux live) :
# 1 unité de devise = RATE_TND[devise] TND. À ajuster ici si besoin, puis rebuild.
RATE_TND = {"TND": 1.0, "EUR": 3.40, "USD": 3.10, "GBP": 3.90, "MAD": 0.31, "IDR": 0.0002}

MILLIME = 1000  # 1 TND = 1000 millimes (unité entière de stockage, toutes devises confondues)


def vers_tnd(montant_int, devise):
    """Montant entier (plus petite unité de SA devise) -> entier en millimes TND.

    1) entier -> montant réel : / 10^décimales(devise)   (ex. 6282 EUR -> 62.82)
    2) -> TND réel            : × taux de change
    3) -> millimes TND entier : × 1000, arrondi
    Devise inconnue -> traitée comme 2 décimales / taux 0 (montant neutralisé + à signaler).
    """
    if montant_int is None:
        return None
    reel = montant_int / (10 ** DECIMALES.get(devise, 2))
    return round(reel * RATE_TND.get(devise, 0.0) * MILLIME)


# --------------------------------------------------------------------------- #
# A3/D1 — Nettoyage du nom (SOURCE UNIQUE, réutilisée par pipeline.py)
# Retire en tête : tag crochet, code produit, petite quantité -> bascule la qté dans cnt.
# D2 : on ne touche PAS à un « xN » en fin de nom (OEUFS x12 = conditionnement, pas qté).
# --------------------------------------------------------------------------- #
_RE_TAG = re.compile(r"^\s*\[[^\]]*\]\s*")              # "[REG] "
_RE_CODE = re.compile(r"^\s*\d{3,}(?:[-/]\d+)*\s+")     # "0571-1854 ", "1002-0060 "
_RE_QTE_TETE = re.compile(r"^\s*(\d{1,2})\s+(?=\D)")    # "1 EGG TART" -> qté 1 + "EGG TART"


def nettoyer_nom(it):
    """Nettoie le nom : retire en boucle tag / code produit / quantité collés en tête,
    et bascule la quantité vers `cnt` (si `cnt` est vide). Le modèle duplique parfois
    la quantité (dans `cnt` ET `nm`) -> on strippe `nm` même si `cnt` est déjà rempli.
    Restaure l'appariement avec le nom de la vérité terrain sans défaire l'anti-swap.
    """
    nom = it.get("nm")
    if not isinstance(nom, str):
        return it
    qte = None
    while True:
        nom2 = _RE_TAG.sub("", _RE_CODE.sub("", nom))   # tag + code produit
        m = _RE_QTE_TETE.match(nom2)
        if m:
            qte = qte or m.group(1)                      # 1re quantité vue -> cnt
            nom2 = nom2[m.end():]
        if nom2 == nom:                                  # plus rien à retirer
            break
        nom = nom2
    if qte and not (it.get("cnt") or "").strip():
        it["cnt"] = qte
    it["nm"] = nom.strip() or None
    return it


# --------------------------------------------------------------------------- #
# Nettoyage d'un article (A + B + C + D)
# --------------------------------------------------------------------------- #
def clean_article(raw, categorie_nom=None):
    """Nettoie/valide un article de menu avant insertion.

    `raw` : dict brut (clés `nm`, `cnt`, `price`, `unitprice` — telles que gt_parse / LLM).
    `categorie_nom` : nom de catégorie EFFECTIF (après résolution/fallback), pour la règle C6.

    Retourne (champs, flags) où
      champs = {nom, quantite, prix, prix_unitaire}   (valeurs normalisées / dérivées)
      flags  = liste de drapeaux (dérivation + anomalies), vide si article propre et complet.
    """
    it = dict(raw)
    flags = []

    # A3 + D1 : nom (nettoyage en tête ; D2 : « xN » final laissé intact)
    it = nettoyer_nom(it)
    nom = it.get("nm")
    if isinstance(nom, str):
        nom = re.sub(r"\s+", " ", nom).strip() or None
    if not nom:
        flags.append("nom_manquant")

    # A1/A2 : normalisation
    P = to_int(it.get("price"))       # prix total de la ligne
    U = to_int(it.get("unitprice"))   # prix unitaire
    Q = to_qty(it.get("cnt"))         # quantité

    # B : dérivation — comble UNIQUEMENT les NULL, n'écrase jamais une valeur présente.
    #     On classe par ce qui est connu ; on ne déduit jamais une inconnue d'une autre.
    if P is not None and U is not None and Q is not None:
        pass                                               # B0 : complet -> validation (C3)
    elif P is not None and Q is not None:                  # B1 : U manquant
        if Q:
            U = round(P / Q); flags.append("prix_unit_derive")
        else:
            flags.append("valeur_nulle")
    elif U is not None and Q is not None:                  # B2 : P manquant
        P = round(U * Q); flags.append("prix_derive")
    elif P is not None and U is not None:                  # B3 : Q manquant
        if U:
            Q = float(round(P / U)); flags.append("qte_derivee")
        else:
            flags.append("valeur_nulle")
    elif P is not None:                                    # B4 : prix seul
        Q, U = 1.0, P; flags.append("qte_supposee")
    elif U is not None:                                    # B5 : prix unitaire seul
        Q, P = 1.0, U; flags.append("qte_supposee")
    elif Q is not None:                                    # B6 : quantité seule, aucun prix
        flags.append("prix_manquant")
    # else : tout NULL -> rien à faire

    # C : validation (ne modifie rien, pose des drapeaux)
    if P is not None and P <= 0:
        flags.append("prix_invalide")
    if Q is not None and Q <= 0:
        flags.append("qte_invalide")
    if None not in (P, U, Q) and abs(P - U * Q) > TOL:
        flags.append("incoherence_prix")                   # C3 : on signale, on ne force pas
    if None not in (P, U, Q) and Q >= 1 and U > P:
        flags.append("prix_unit_suspect")
    if categorie_nom and str(categorie_nom).strip().lower() == "autre":
        flags.append("ligne_non_produit")                  # C6 : signalement, pas erreur

    champs = {"nom": nom, "quantite": Q, "prix": P, "prix_unitaire": U}
    return champs, flags


# --------------------------------------------------------------------------- #
# E — Cohérence au niveau ticket (après nettoyage des lignes)
# --------------------------------------------------------------------------- #
def _ecart_relatif(a, b):
    return abs(a - b) / max(abs(b), 1)


def check_ticket(total, subtotal, tax, somme_lignes, n_lignes):
    """Drapeaux de cohérence du ticket (entiers, plus petite unité). Ne modifie rien."""
    flags = []
    if n_lignes == 0:
        if total is not None:
            flags.append("ticket_vide")
        return flags
    # E1 : somme des lignes vs subtotal (ou total à défaut)
    base = subtotal if subtotal is not None else total
    if base is not None and somme_lignes is not None and _ecart_relatif(somme_lignes, base) > TOL_TICKET:
        flags.append("total_incoherent")
    # E2 : subtotal + tax == total
    if None not in (subtotal, tax, total) and _ecart_relatif(subtotal + tax, total) > TOL_TICKET \
            and "total_incoherent" not in flags:
        flags.append("total_incoherent")
    return flags


def joindre(flags):
    """Liste de drapeaux -> chaîne pour la colonne `anomalie` (None si vide)."""
    return ";".join(flags) if flags else None
