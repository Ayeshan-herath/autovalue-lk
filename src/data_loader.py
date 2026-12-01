"""Load source data without cleaning or modifying it."""
from pathlib import Path
import json

import pandas as pd


def load_data(path, *, records_key=None, encoding="utf-8-sig", sheet_name=0):
    """Load CSV, Excel or JSON into a DataFrame.

    For a JSON object, provide a dotted records_key (e.g. ``data.listings``)
    pointing to an array of records. Root arrays need no key.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls", ".json"}:
        raise ValueError(f"Unsupported dataset format: {suffix or '(none)'}")
    try:
        if suffix == ".csv":
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path, sheet_name=sheet_name)
        with path.open(encoding=encoding) as stream:
            records = json.load(stream)
        if records_key:
            for key in records_key.split("."):
                records = records[key]
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise ValueError("JSON records must be an array of objects; specify records_key for nested arrays")
        return pd.json_normalize(records)
    except (UnicodeError, OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not load {path}: {exc}") from exc
