# AutoValue LK

AutoValue LK is a project for understanding Sri Lankan used passenger-vehicle **asking prices**, not transaction values. Read [the data register](data/README.md), [audit](reports/data_audit/data_quality_summary.md), and [notebook](notebooks/01_data_understanding.ipynb). The project focuses on notebooks and the local Python prediction workflow. The local proposal and research notes are excluded from Git.

The [preparation notebook](notebooks/02_data_preparation.ipynb) combines historical and February records into a local candidate file with full LKR prices and a row-level decision ledger. May remains under review pending validated extraction. Raw datasets and generated CSVs are ignored by Git. Source rights and passenger-car scope remain unresolved, so the candidate file is not yet a validated training release. Run `python -m src.data_validation` for the aggregate source audit.

The [EDA notebook](notebooks/03_eda_and_validation.ipynb) explores training records, checks lineage and feature-only split overlap, and reports values requiring review. Run notebook 02 before notebook 03. Canonical punctuation/spacing aliases stay in one partition, with train taking precedence over validation and test. EDA does not remove flagged rows or fit a model.

The [model preprocessing notebook](notebooks/04_model_preprocessing.ipynb) parks target/scope review records, sanitizes optional specifications, and fits imputation, scaling and sparse one-hot encoding on training features only. It transforms the fixed validation/test partitions and saves a local `models/preprocessor.joblib` plus an ignored decision ledger. No regression model is trained. Eight input features currently produce 1,772 encoded columns; no source identifiers, split labels or target values are included in those features. Refit preprocessing inside each training fold if using cross-validation.

The [baseline notebook](notebooks/05_baseline_models.ipynb) fits median-price and Ridge pipelines on 9,191 training rows and compares them on 1,910 validation rows. Validation MAE is approximately LKR 2,778,804 for the median benchmark and LKR 971,531 for Ridge. Ridge produces 46 non-positive validation predictions, so it remains a provisional baseline. This development notebook does not score internal test or November data; final evaluation is recorded separately below.

The separate [linear-model comparison notebook](notebooks/06_linear_model_comparison.ipynb) compares Ridge, Lasso and Elastic Net with raw and log-price targets. Each is tuned by five-fold grouped cross-validation inside the training set, refitting feature and target transformations per fold and scoring inverse-transformed predictions in LKR. Completed searches are cached locally with input/code/policy fingerprints. Log-price Ridge (alpha=1.0) has the lowest validation MAE, approximately LKR 748,822, with RMSE LKR 2,161,633 and zero non-positive predictions. Log-price Elastic Net is close at MAE LKR 750,791; these scores do not establish statistical superiority. The selected full pipeline is saved locally as `models/linear_candidate.joblib`; it remains the saved linear reference; the selected forest and frozen final scores are reported below.

The [Random Forest notebook](notebooks/07_random_forest_comparison.ipynb) tunes four configurations using the same grouped training folds and compares the selected forest with the linear candidate. Its validation MAE is approximately LKR 685,014 and RMSE LKR 2,073,622, with zero non-positive predictions. That is 8.5% lower MAE than log-price Ridge, but the worst validation error is larger and some vehicle groups remain weak. The forest candidate is saved locally as `models/random_forest_candidate.joblib`; search results are cached separately.

The [freeze and evaluation notebook](notebooks/08_model_freeze_and_evaluation.ipynb) reviews development errors, selects Random Forest, and freezes the exact training-only pipeline and protocol before final evaluation. Internal test MAE is LKR 857,389 and RMSE LKR 2,881,190 on 1,656 records. A limited November cohort of 91 listings (4.9% of the snapshot) has no detected overlap by available checks, with MAE approximately LKR 2,343,911 and RMSE LKR 3,427,422. Vehicle-level independence is not verified, and engine/transmission are absent from the snapshot. The 1,006-row supplementary cohort has incomplete linkage and source-quality limitations and is not an independent benchmark. General reuse rights remain unverified. Frozen artifacts and recorded scores are local and ignored by Git; these observed final results must not drive further tuning while being treated as untouched holdouts.

## Local predictions

Open [09_example_price_predictions.ipynb](notebooks/09_example_price_predictions.ipynb) for an editable example vehicle, estimated LKR price and support warnings. Fictional inputs have no invented actual prices. An optional reference-price cell computes one-record error only when a real asking price/source is supplied; a separate section illustrates recorded test predictions with genuine labels. No fitting or new benchmark evaluation occurs in this demo.

[src/predict.py](src/predict.py) provides `predict_vehicle(vehicle)` or a reusable `FrozenVehiclePredictor` using the trusted frozen bundle. It checks the protocol fingerprint, feature schema, preprocessing source and runtime compatibility. The current artifact requires scikit-learn 1.7.2, now pinned in requirements.

```powershell
python -m src.predict --example
```

The example is a fictional vehicle specification for software demonstration. To supply inputs, pipe a JSON object on stdin, or call Python directly:

```python
from src.predict import predict_vehicle

result = predict_vehicle({
    "make": "Toyota", "model": "Vitz", "year": 2015,
    "engine_cc": 1300, "mileage_km": 80000,
    "fuel_type": "Petrol", "transmission": "Automatic", "location": "Colombo",
})
```

Make, model and integer year (1886-2026) are required; other fields may be omitted or null. Numeric fields use cc and km. Unexpected fields, including asking price, are rejected. Output includes `estimate_lkr`, `currency`, `model_version`, `normalized_input`, `support_status` and structured `warnings`. No prediction interval is invented.

`provisional` means individual categories passed the guards; it does not verify the make/model combination, condition or market coverage. `limited_information` indicates missing/ignored optional values or unseen optional categories. `unsupported` returns a null estimate for an unseen make/model. This abstention is a wrapper policy, not a change to the frozen pipeline or its recorded evaluation cohort/scores. Neither the model nor preprocessing is refitted here. Source/scope and external-evaluation limitations still apply. This is a local interface; no backend server is implemented.

## Setup

From PowerShell in the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name autovalue-lk --display-name "Python (AutoValue LK)"
jupyter lab
```

Choose **Python (AutoValue LK)** in Jupyter. If activation is restricted, use `.\.venv\Scripts\python.exe` directly. No project-local virtual environment existed at initialization; the audit used the existing Anaconda Python environment.

Run `python -m pytest -q`. Run `python build_audit.py` to refresh the aggregate CSV reports and generate the notebook, then execute the notebook in Jupyter from the root or notebooks directory. This overwrites generated audit reports and the notebook; preserve manual changes first. Raw datasets are ignored by Git and must be acquired separately as described in the data register. Do not publish the data or notebook outputs containing listing details without verifying rights.

Verification on 2026-12-03: **63 tests passed**, all nine notebooks validated and their code cells compiled, and a prediction using the real frozen bundle succeeded. Git stores notebook code and explanations with outputs removed; local executed notebooks retain their outputs. Model files and caches are excluded, so a fresh clone alone cannot make predictions. Obtain authorized inputs and trusted local artifacts before running the workflow. Notebook 08 preserves an existing frozen bundle and cached evaluation; do not delete these to revise the observed version-1 result.

The [next-cycle plan](DEVELOPMENT_ROADMAP.md#next-development-cycle) preserves the current evaluation and requires fresh untouched data for a changed model. The [permission evidence](data/README.md#permission-evidence-checked-2026-12-03) remains incomplete; further integration, training, model distribution or deployment depends on resolving it. The progress PDF is kept locally under `output/pdf/`.
