"""Non-destructive helpers for exploratory data quality checks."""
import pandas as pd


def missing_values(frame):
    counts = frame.isna().sum()
    return pd.DataFrame({'missing_count': counts, 'missing_percent': counts.div(len(frame)).mul(100) if len(frame) else 0})


def numeric_price(series):
    """Parse plain amounts and Rs. prefixes only; unrecognized units stay unknown."""
    s = series.astype('string').str.strip()
    cleaned = s.str.replace(r'(?i)^rs\.?\s*', '', regex=True).str.replace(',', '', regex=False)
    return pd.to_numeric(cleaned.where(cleaned.str.fullmatch(r'[+-]?\d+(?:\.\d+)?', na=False)), errors='coerce')
