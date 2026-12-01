# Data register

Downloaded 2026-12-01. Raw bytes are preserved under descriptive names; the original Kaggle ZIP is retained as `raw/kaggle_download.zip`. No source files were present initially. Public access does not establish reuse rights: all four sources need license and underlying marketplace terms verification before integration, redistribution or model use.

| Candidate | Source and original filename | Local file | Inspected shape | Collection period and verification | Limitations |
|---|---|---|---|---|---|
| Historical | [Kaggle](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset), `car_price_dataset.csv` | `raw/kaggle_historical.csv` | 9,788 × 17 | Unknown; listing dates do not establish collection dates | Training candidate; price unit unverified, index may mask duplicates. |
| February | [GitHub CSV](https://github.com/GayendraSHK/Vehicle-Price-Predictor/blob/main/riyasewana_search_20260220_174117.csv), `riyasewana_search_20260220_174117.csv` | `raw/riyasewana_feb_2026.csv` | 3,525 × 15 | 2026-02-20 inferred from filename; `scrape_date` source-provided, not independently verified | Training candidate; contacts and repeated rows require care. |
| May | [GitHub workbook](https://github.com/anucr/vehicle-appraiser/blob/main/riyasewana-com-2026-05-29-2_partial.xlsx), `riyasewana-com-2026-05-29-2_partial.xlsx` | `raw/riyasewana_may_2026.xlsx` | 10,931 × 11, first sheet `Sheet1` | 2026-05-29 inferred from filename, not independently verified | Training candidate; partial workbook, combined text fields. |
| November | [Independent JSON](https://seyone.dev/data/sl-used-cars-2026-11-23.json), `sl-used-cars-2026-11-23.json` | `external/vehicles_nov_2026.json` | Not inspected | Source metadata states 2026-11-23; independent verification pending | Isolated evaluation candidate; labels, feature and price distributions must not inform development or tuning. |

Checksums and training inventory are in [dataset_inventory.csv](../reports/data_audit/dataset_inventory.csv); the notebook records external size and checksum without analyzing records. The November source contains aggregate information as well as records; avoid browsing its contents during development. Verify overlap and access rights under a frozen evaluation protocol.

To reacquire, use the linked source pages and their normal download controls or official Kaggle API, then copy unmodified files to these paths. Do not bypass authentication or restrictions. CSVs are UTF-8 with optional BOM; the workbook is Excel. Keep raw files and personal information out of version control. `interim` and `processed` are reserved for later milestones.
