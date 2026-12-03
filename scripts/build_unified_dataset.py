"""Fusionne les 2 lots synthétiques (courses + receipts_eval) en UN dataset unifié.

Sortie : data/tickets/
    images/            toutes les images (synth_* + receipt_*)
    ground_truth.json  160 entrées, schéma unique (catégories baked par article)
    README.md

Schéma d'une entrée :
    {id, image, source, magasin, date, devise, gt_parse:{menu[+categorie,+sous_categorie], sub_total, total}}

Sources lues :
    synthetic_receipts/ground_truth.json (+images)   -> source 'courses'
    data/receipts_eval/annotations/*.json (+images zip) -> source 'receipts_eval'

Usage : python scripts/build_unified_dataset.py --images-v2 <dossier images receipts_eval>
"""
import argparse
import json
import re
import shutil
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "tickets"
TAXO = json.loads((ROOT / "data" / "taxonomie.json").read_text(encoding="utf-8"))
NOM_TO_GROUPE = {nom: grp for grp, cats in TAXO.items() for nom in cats}

DOMAINE_FR = {
    "supermarket": "supermarché", "pharmacy": "pharmacie", "fuel": "carburant",
    "clothing": "vêtements", "cinema": "cinéma", "taxi": "taxi", "train": "train",
    "parking": "parking", "auto_repair": "garage", "electronics": "électronique",
    "hardware": "quincaillerie", "bookstore": "librairie", "hotel": "hôtel",
    "salon": "salon de beauté", "pet": "animalerie", "florist": "fleuriste",
    "sports": "sport", "telecom": "télécom", "home_decor": "décoration",
    "laundry": "pressing",
}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return s.lower().strip()


_CANON = {_norm(n): n for n in NOM_TO_GROUPE}      # nom normalisé -> nom canonique taxonomie


def _cat(sous_label):
    """Label (accents/casse variables) -> (categorie=groupe, sous_categorie=nom canonique)."""
    nom = _CANON.get(_norm(sous_label), "autre")
    return NOM_TO_GROUPE[nom], nom


def _annote(menu, sous_par_nm):
    """Ajoute categorie + sous_categorie à chaque article du menu."""
    if isinstance(menu, dict):
        menu = [menu]
    for it in menu:
        cat, sous = _cat(sous_par_nm(it.get("nm")))
        it["categorie"] = cat
        it["sous_categorie"] = sous
    return menu


def charge_courses():
    src = ROOT / "synthetic_receipts"
    data = json.loads((src / "ground_truth.json").read_text(encoding="utf-8"))
    entrees = []
    for rec in data:
        gt = rec["ground_truth"]["gt_parse"]
        meta = rec.get("synthetic_meta", {})
        par_nm = {c["nm"]: c["categorie"] for c in meta.get("categories", [])}
        gt["menu"] = _annote(gt.get("menu", []), lambda nm: par_nm.get(nm))
        img = rec["image"]
        entrees.append({
            "id": Path(img).stem, "image": "images/" + img, "source": "courses",
            "magasin": meta.get("magasin"), "date": meta.get("date"),
            "devise": meta.get("devise", "TND"), "gt_parse": gt,
        })
    return entrees, src / "images"


def charge_receipts_eval():
    src = ROOT / "data" / "receipts_eval" / "annotations"
    entrees = []
    for f in sorted(src.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        meta, gt = d.get("meta", {}), d.get("gt_parse", {})
        sous = DOMAINE_FR.get(meta.get("domain"), "autre")   # domaine ticket -> sous-cat (uniforme)
        gt["menu"] = _annote(gt.get("menu", []), lambda nm: sous)
        entrees.append({
            "id": f.stem, "image": "images/" + f.stem + ".jpg", "source": "receipts_eval",
            "magasin": meta.get("store_name"), "date": (meta.get("datetime") or "")[:10],
            "devise": meta.get("currency"), "gt_parse": gt,
        })
    return entrees


def main(images_v2):
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    courses, img_courses = charge_courses()
    reval = charge_receipts_eval()
    toutes = courses + reval
    (OUT / "ground_truth.json").write_text(
        json.dumps(toutes, ensure_ascii=False, indent=2), encoding="utf-8")

    # images
    n_img = 0
    for jpg in img_courses.glob("*.jpg"):
        shutil.copy2(jpg, OUT / "images" / jpg.name); n_img += 1
    if images_v2:
        for jpg in Path(images_v2).glob("*.jpg"):
            shutil.copy2(jpg, OUT / "images" / jpg.name); n_img += 1

    na = sum(len(e["gt_parse"].get("menu", [])) for e in toutes)
    print(f"Dataset unifié -> {OUT}")
    print(f"  tickets : {len(toutes)} (courses {len(courses)} + receipts_eval {len(reval)})")
    print(f"  articles : {na}  |  images copiées : {n_img}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-v2", default="", help="dossier des images receipts_eval (jpg)")
    main(ap.parse_args().images_v2)
