# Preliminary data dictionary

Mappings are hypotheses based on observed column names and samples, not an integration schema. Full observed columns and dtypes are in [feature_compatibility.csv](../reports/data_audit/feature_compatibility.csv). Missing features are not assumed to be present in free text.

| Concept | Historical | February | May | Notes |
|---|---|---|---|---|
| Make / model | `Brand`, `Model` | `make`, `model` | Embedded in `data` title | May extraction and February model variants need validation. |
| Year | `YOM` | `yom` | `data2` | May meaning inferred from samples; verify. |
| Asking price | `Price` | `price` | `price` | Owner specifies historical values are in LKR lakhs (multiply by 100,000); publisher confirmation remains outstanding. May contains formatted and non-numeric text. |
| Engine capacity | `Engine (cc)` | `engine_cc` | Not separately observed | February field is text; verify units. |
| Transmission / fuel | `Gear`, `Fuel Type` | `gear`, `fuel_type` | Not separately observed | Categories may differ. |
| Mileage / location | `Millage(KM)`, `Town` | `mileage`, `location` | Combined in `data3` | February strings and May combined text need unit and encoding checks. |
| Condition | `Condition` | No separate field | No separate field | Do not infer condition from missing fields. |
| Listing / collection date | `Date` | `scrape_date` | Date fragments in text | Listing date differs from collection date; fragments may omit year. |
| Listing identity | `Unnamed: 0` is a row index, not confirmed ad ID | `url` | No ad URL identified; scraper order is not a verified ad ID | Scraper start URLs refer to search pages. |
| Additional fields | leasing and equipment flags | options, details, contact | scraper metadata, image and other data fields | Contact and free text can contain personal information. |

## Frozen November evaluation mapping

Individual records are in `listings`. The structured `model` contains an explicit manufacturer prefix; split it using known training manufacturer labels without parsing free-text titles. `modelYear` maps to year, `priceLkr` is full LKR, `mileageKm` is km, `fuel` maps to fuel type and `district` to location. Engine and transmission are absent and remain missing for the frozen imputer/encoder. Keep condition missingness explicit. Advertisement identifiers are hashed for overlap checks and are not model inputs. Seller labels and titles are omitted from mapped outputs. These mappings support a limited snapshot evaluation, not a new training source or verified reuse permission.
