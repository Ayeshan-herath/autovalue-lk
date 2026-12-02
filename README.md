# AutoValue LK

AutoValue LK is a project for understanding Sri Lankan used passenger-vehicle **asking prices**, not transaction values. Read [the data register](data/README.md), [audit](reports/data_audit/data_quality_summary.md), and [notebook](notebooks/01_data_understanding.ipynb). The local proposal and research notes are excluded from Git.

The [preparation notebook](notebooks/02_data_preparation.ipynb) combines historical and February records into a local candidate file with full LKR prices and a row-level decision ledger. May remains under review pending validated extraction. Raw datasets and generated CSVs are ignored by Git. Source rights and passenger-car scope remain unresolved, so the candidate file is not yet a validated training release. Run `python -m src.data_validation` for the aggregate source audit.

The [EDA notebook](notebooks/03_eda_and_validation.ipynb) explores training records, checks lineage and feature-only split overlap, and reports values requiring review. Run notebook 02 before notebook 03. Canonical punctuation/spacing aliases stay in one partition, with train taking precedence over validation and test. EDA does not remove flagged rows or fit a model.

The [model preprocessing notebook](notebooks/04_model_preprocessing.ipynb) parks target/scope review records, sanitizes optional specifications, and fits imputation, scaling and sparse one-hot encoding on training features only. It transforms the fixed validation/test partitions and saves a local `models/preprocessor.joblib` plus an ignored decision ledger. No regression model is trained. Eight input features currently produce 1,772 encoded columns; no source identifiers, split labels or target values are included in those features. Refit preprocessing inside each training fold if using cross-validation.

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
