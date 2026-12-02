"""Generateur de tickets de caisse synthetiques (magasins de courses du quotidien).

Les tickets imitent le style CORD (papier thermique, police a chasse fixe, photo
legerement penchee et floue) mais sont 100 % synthetiques : magasins fictifs,
dates et articles tires au hasard avec une graine fixe.
Verite terrain au format proche de CORD (gt_parse) + metadonnees (magasin, date,
categorie de chaque article). Prix en millimes (1,300 = 1,300 DT = 1300).
"""
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 42
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("synthetic_receipts")
(OUT / "images").mkdir(parents=True, exist_ok=True)

FONT = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"
FONT_B = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"

STORES = [  # fictifs
    ("MINI MARCHE EL BARAKA", "12 Rue de la Liberte"),
    ("SUPERETTE LES DELICES", "5 Avenue du Sahel"),
    ("EPICERIE DU COIN", "27 Rue des Oliviers"),
    ("MARCHE FRAIS DU CENTRE", "3 Place du Marche"),
    ("SUPERETTE AL AMAL", "88 Avenue Bourguiba"),
    ("MINI MARKET LA PALMERAIE", "14 Rue des Jasmins"),
]

# (nom, categorie, prix unitaire en millimes, vendu au poids/unite)
ITEMS = [
    ("LAIT DEMI-ECREME 1L", "produits laitiers", 1300, "u"),
    ("YAOURT NATURE x4", "produits laitiers", 1900, "u"),
    ("FROMAGE TRIANGLES x8", "produits laitiers", 2400, "u"),
    ("BEURRE 250G", "produits laitiers", 4200, "u"),
    ("OEUFS x6", "produits frais", 1800, "u"),
    ("OEUFS x12", "produits frais", 3400, "u"),
    ("BAGUETTE", "boulangerie", 250, "u"),
    ("PAIN COMPLET", "boulangerie", 900, "u"),
    ("CROISSANT", "boulangerie", 800, "u"),
    ("TOMATES KG", "fruits et legumes", 1800, "kg"),
    ("POMMES DE TERRE KG", "fruits et legumes", 1500, "kg"),
    ("OIGNONS KG", "fruits et legumes", 1200, "kg"),
    ("BANANES KG", "fruits et legumes", 4800, "kg"),
    ("ORANGES KG", "fruits et legumes", 2600, "kg"),
    ("POULET ENTIER KG", "viande et poisson", 9800, "kg"),
    ("VIANDE HACHEE KG", "viande et poisson", 22000, "kg"),
    ("THON HUILE 160G", "epicerie", 3200, "u"),
    ("PATES SPAGHETTI 500G", "epicerie", 950, "u"),
    ("COUSCOUS 1KG", "epicerie", 1700, "u"),
    ("RIZ 1KG", "epicerie", 2500, "u"),
    ("SUCRE 1KG", "epicerie", 1200, "u"),
    ("HUILE TOURNESOL 1L", "epicerie", 4500, "u"),
    ("HARISSA 380G", "epicerie", 1400, "u"),
    ("CONCENTRE TOMATE 400G", "epicerie", 1600, "u"),
    ("CAFE MOULU 250G", "epicerie", 6500, "u"),
    ("THE VERT 100G", "epicerie", 2200, "u"),
    ("EAU MINERALE 1.5L", "boissons", 700, "u"),
    ("JUS ORANGE 1L", "boissons", 2300, "u"),
    ("LIMONADE 1L", "boissons", 1500, "u"),
    ("LESSIVE LIQUIDE 2L", "entretien", 9500, "u"),
    ("LIQUIDE VAISSELLE 500ML", "entretien", 3100, "u"),
    ("PAPIER TOILETTE x6", "hygiene", 4900, "u"),
    ("SAVON 100G", "hygiene", 1100, "u"),
    ("DENTIFRICE 75ML", "hygiene", 3300, "u"),
]


def fmt(m):
    """1300 -> '1,300' ; 45500 -> '45,500' (millimes, comme CORD ecrit 60,000)."""
    return f"{m // 1000:,}".replace(",", " ") + f",{m % 1000:03d}" if m >= 1000 else f"0,{m:03d}"


def make_ticket(rng):
    store, addr = rng.choice(STORES)
    dt = datetime(2026, 1, 1) + timedelta(
        days=rng.randint(0, 330), hours=rng.randint(7, 21), minutes=rng.randint(0, 59))
    n_items = rng.choice([2, 3, 3, 4, 4, 5, 6, 7, 8, 10])
    picks = rng.sample(ITEMS, n_items)
    lines = []
    for nom, cat, pu, kind in picks:
        if kind == "kg":
            qty = round(rng.choice([0.5, 0.75, 1, 1.25, 1.5, 2, 2.5]), 3)
            total = int(round(pu * qty / 10.0)) * 10  # arrondi aux 10 millimes
            qty_txt = f"{qty:.3f} kg"
        else:
            qty = rng.choice([1, 1, 1, 2, 2, 3])
            total = pu * qty
            qty_txt = str(qty)
        lines.append(dict(nom=nom, cat=cat, qty=qty, qty_txt=qty_txt, pu=pu, total=total, kind=kind))
    total = sum(l["total"] for l in lines)
    with_tva = rng.random() < 0.4
    tax = int(round(total * 0.07 / 10.0)) * 10 if with_tva else None  # TVA incluse affichee
    paid = total if rng.random() < 0.35 else ((total // 5000) + 1) * 5000
    change = paid - total
    return dict(store=store, addr=addr, dt=dt, lines=lines, total=total, tax=tax,
                paid=paid, change=change, no=rng.randint(1000, 99999))


def render(t, rng):
    W = 34  # colonnes
    rows = []  # (texte, gras)
    c = lambda s: s.center(W)
    rows += [(c(t["store"]), True), (c(t["addr"]), False), (c("TEL 71 000 000"), False), ("", False)]
    rows += [(f"{t['dt']:%d/%m/%Y %H:%M}".ljust(W - 9) + f"N {t['no']:05d}".rjust(9), False), ("-" * W, False)]
    for l in t["lines"]:
        rows.append((l["nom"][:W], False))
        if l["kind"] == "kg" or l["qty"] > 1:
            left = f"  {l['qty_txt']} x {fmt(l['pu'])}"
            rows.append((left.ljust(W - 10) + fmt(l["total"]).rjust(10), False))
        else:
            rows.append((" " * (W - 10) + fmt(l["total"]).rjust(10), False))
    rows.append(("-" * W, False))
    rows.append(("TOTAL TTC".ljust(W - 12) + (fmt(t["total"]) + " DT").rjust(12), True))
    if t["tax"] is not None:
        rows.append(("DONT TVA".ljust(W - 12) + fmt(t["tax"]).rjust(12), False))
    rows.append(("ESPECES".ljust(W - 12) + fmt(t["paid"]).rjust(12), False))
    rows.append(("RENDU".ljust(W - 12) + fmt(t["change"]).rjust(12), False))
    rows += [("", False), (c("MERCI DE VOTRE VISITE"), False), (c("DONNEES SYNTHETIQUES"), False)]

    fs = 22
    f, fb = ImageFont.truetype(FONT, fs), ImageFont.truetype(FONT_B, fs)
    cw = f.getlength("M")
    lh = int(fs * 1.35)
    pad = 28
    pw, ph = int(cw * W) + 2 * pad, lh * len(rows) + 2 * pad + 20
    paper = Image.new("RGB", (pw, ph), (rng.randint(238, 250),) * 3)
    d = ImageDraw.Draw(paper)
    ink = rng.randint(25, 70)
    y = pad
    for txt, bold in rows:
        d.text((pad, y), txt, font=fb if bold else f, fill=(ink, ink, ink))
        y += lh

    # bords dentelés en bas / haut
    # fond (table) + placement
    bw, bh = pw + rng.randint(120, 260), ph + rng.randint(100, 220)
    base = rng.randint(70, 150)
    bg = np.full((bh, bw, 3), base, dtype=np.float32)
    bg += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9, bg.shape)
    bgim = Image.fromarray(np.clip(bg, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(2.2))
    ang = rng.uniform(-3.5, 3.5)
    rot = paper.convert("RGBA").rotate(ang, expand=True, resample=Image.BICUBIC)
    # ombre
    shadow = Image.new("RGBA", rot.size, (0, 0, 0, 0))
    shadow.paste((0, 0, 0, 90), mask=rot.split()[3])
    shadow = shadow.filter(ImageFilter.GaussianBlur(9))
    bw, bh = max(bw, rot.width + 80), max(bh, rot.height + 80)
    canvas = bgim.resize((bw, bh)).convert("RGBA")
    ox, oy = (bw - rot.width) // 2 + rng.randint(-20, 20), (bh - rot.height) // 2 + rng.randint(-20, 20)
    canvas.alpha_composite(shadow, (ox + 8, oy + 10))
    canvas.alpha_composite(rot, (ox, oy))
    img = canvas.convert("RGB").filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    arr = np.asarray(img).astype(np.float32)
    arr *= rng.uniform(0.85, 1.08)  # exposition
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2, 6), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def gt(t):
    menu = []
    for l in t["lines"]:
        m = {"nm": l["nom"], "cnt": l["qty_txt"].replace(" kg", ""), "price": fmt(l["total"])}
        if l["kind"] == "kg" or l["qty"] > 1:
            m["unitprice"] = fmt(l["pu"])
        menu.append(m)
    parse = {"menu": menu if len(menu) > 1 else menu[0],
             "total": {"total_price": fmt(t["total"]), "cashprice": fmt(t["paid"]),
                       "changeprice": fmt(t["change"])}}
    if t["tax"] is not None:
        parse["sub_total"] = {"tax_price": fmt(t["tax"])}
    return {"gt_parse": parse}


def main():
    rng = random.Random(SEED)
    meta = []
    for i in range(N):
        t = make_ticket(rng)
        img = render(t, rng)
        name = f"synth_{i:03d}.jpg"
        img.save(OUT / "images" / name, quality=88)
        meta.append({
            "image": name, "ground_truth": gt(t),
            "synthetic_meta": {
                "magasin": t["store"], "date": f"{t['dt']:%Y-%m-%d}", "devise": "TND",
                "unite_prix": "millimes", "source": "synthetique", "seed": SEED,
                "categories": [{"nm": l["nom"], "categorie": l["cat"]} for l in t["lines"]],
            }})
    (OUT / "ground_truth.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{N} tickets ecrits dans {OUT}")


if __name__ == "__main__":
    main()
