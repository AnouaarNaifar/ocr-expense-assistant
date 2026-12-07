# Dataset de tickets synthétiques unifié

Fusion des deux lots synthétiques générés pour le projet, dans **un schéma unique**.
Produit par `scripts/build_unified_dataset.py` (sources : `synthetic_receipts/` +
`data/receipts_eval/`, désormais consolidées ici).

## Contenu
| Chemin | Description |
|---|---|
| `images/` | 160 images (`synth_000..059` courses + `receipt_000..099` multi-domaines) |
| `ground_truth.json` | 160 entrées, schéma unifié ci-dessous |

## Schéma d'une entrée
```json
{
  "id": "synth_000",
  "image": "images/synth_000.jpg",
  "source": "courses" | "receipts_eval",
  "magasin": "MINI MARKET LA PALMERAIE",
  "date": "2026-02-27",
  "devise": "TND",
  "gt_parse": {
    "menu": [
      { "nm": "...", "cnt": "...", "price": "...", "unitprice": "...",
        "categorie": "Alimentation", "sous_categorie": "viande et poisson" }
    ],
    "sub_total": { "subtotal_price": "...", "tax_price": "..." },
    "total": { "total_price": "...", ... }
  }
}
```

## Notes
- `gt_parse` suit le format **CORD-v2** (menu / sub_total / total).
- **Catégories baked** par article : `categorie` = groupe (6 catégories), `sous_categorie` = nom fin
  de la taxonomie (`data/taxonomie.json`). Vérité terrain (`cat_source='synthetique'` en base).
- Montants laissés **tels quels** (chaînes) ; devise conservée mais non convertie.
- 2 lots : `courses` (60, TND, catégories alimentaires fines) et `receipts_eval`
  (100, multi-devises, catégorie = domaine du ticket).
- Chargé en base par `src/build_db.py` → table `ticket` + `line_item`.
