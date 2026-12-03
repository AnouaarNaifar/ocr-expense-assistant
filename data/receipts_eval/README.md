# Synthetic multi-domain receipts (100) for OCR evaluation

Generated with `generate_receipts.py --n 100 --seed 42`. Every store, address, person and number is fictional.

## Contents
| Path | What it is |
|---|---|
| `images/receipt_XXX.jpg` | Receipt photo (receipt on a background, rotated, blurred and degraded depending on difficulty) |
| `annotations/receipt_XXX.json` | Full label: `meta`, `image_size`, `gt_parse`, `valid_line` |
| `metadata.jsonl` | One line per image in HF `naver-clova-ix/cord-v2` format (`file_name` and `ground_truth` → `{"gt_parse": ...}`) |
| `summary.csv` | One row per receipt: domain, region, currency, totals, payment, layout, difficulty |
| `debug/*_boxes.jpg` | Images with word boxes drawn on them, for checking the labels by eye |

## Coverage
* **20 domains × 5 receipts each:** supermarket, pharmacy, fuel, electronics, clothing, hardware, bookstore, parking, taxi, hotel, cinema, salon, pet, auto_repair, florist, sports, telecom, home_decor, laundry, train
* **6 regions / 5 currencies:** FR (EUR), MA (MAD), US (USD), UK (GBP), IE (EUR), ID (IDR, like CORD). French and English text.
* **Tax regimes:** VAT included, with an A/B/C rate table (FR/MA/UK/IE), and sales tax added on top (US/ID)
* **Layouts:** `inline`, `twoline` (qty × unit price on a second line), `columns` (QTY/ITEM/PU/TOTAL header)
* **Difficulty:** clean (about 40%), medium (about 40%), hard (about 20%). These vary rotation (up to ±7°), ink fading, folds, lighting gradients, blur, downscaling and JPEG quality.

## Labels
`gt_parse` uses only CORD-v2 keys (`menu.nm/cnt/unitprice/price/num/etc/discountprice/vatyn`,
`sub_total.subtotal_price/discount_price/tax_price`, `total.total_price/cashprice/changeprice/creditcardprice/emoneyprice/menuqty_cnt`).
It is built from the text exactly as it is printed on the receipt, and all 100 receipts pass an arithmetic check
(the items add up to the total, and the change matches the cash).
Note that `menu` is always a list, even when there is only one item.

`valid_line` also has categories that CORD does not have (`store.name`, `store.addr`, `store.tel`, `store.taxid`,
`info.date`, `info.time`, `info.datetime`, `info.receipt_no`, `info.cashier`, `info.etc`, `payment.etc`, `sub_total.etc`,
`header`, `footer`, `etc`). Filter them out if your evaluator expects CORD categories only. The quads are in final image pixels, in the order TL, TR, BR, BL.

`meta.domain` is the ground-truth spending category, for evaluating consumption classification.
