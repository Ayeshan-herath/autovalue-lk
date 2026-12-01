"""Non-destructive helpers for exploratory data quality checks."""
from pathlib import Path
import json

import pandas as pd
from src.data_loader import load_data


def missing_values(frame):
    counts = frame.isna().sum()
    return pd.DataFrame({'missing_count': counts, 'missing_percent': counts.div(len(frame)).mul(100) if len(frame) else 0})


def numeric_price(series):
    """Parse plain amounts and Rs. prefixes only; unrecognized units stay unknown."""
    s = series.astype('string').str.strip()
    cleaned = s.str.replace(r'(?i)^rs\.?\s*', '', regex=True).str.replace(',', '', regex=False)
    return pd.to_numeric(cleaned.where(cleaned.str.fullmatch(r'[+-]?\d+(?:\.\d+)?', na=False)), errors='coerce')


TRAINING_PATHS = {
    'historical': 'data/raw/kaggle_historical.csv',
    'feb_2026': 'data/raw/riyasewana_feb_2026.csv',
    'may_2026': 'data/raw/riyasewana_may_2026.xlsx',
}


def duplicate_summary(frame, *, ignore_columns=(), url_column=None):
    """Count exact repeats, repeats without a row index, and URL conflicts.

    Values are not identifiers of the same vehicle. Null and blank URLs are
    excluded. A conflicting URL has at least two distinct non-URL records.
    """
    comparable = frame.drop(columns=list(ignore_columns), errors='ignore')
    result = {
        'rows': len(frame),
        'exact_duplicate_rows': int(frame.duplicated().sum()),
        'duplicates_without_row_index': int(comparable.duplicated().sum()),
    }
    if url_column is not None:
        urls = frame[url_column].astype('string').str.strip()
        valid = frame.loc[urls.notna() & urls.ne('')].copy()
        valid[url_column] = urls.loc[valid.index]
        result['repeated_url_rows'] = int(valid[url_column].duplicated().sum())
        sizes = valid.groupby(url_column, dropna=True).size()
        repeated = sizes[sizes.gt(1)].index
        result['repeated_url_groups'] = len(repeated)
        unique_records = valid.drop(columns=list(ignore_columns), errors='ignore').drop_duplicates()
        conflicts = unique_records.groupby(url_column, dropna=True).size()
        result['conflicting_url_groups'] = int(conflicts.gt(1).sum())
    return result


def shared_key_summary(left, right, left_columns, right_columns):
    """Count shared complete make/model/year keys, not duplicate vehicles."""
    def keys(frame, columns):
        subset = frame.loc[:, columns].astype('string')
        subset = subset.apply(lambda c: c.str.strip().str.casefold())
        subset = subset.mask(subset.eq('')).dropna()
        return set(map(tuple, subset.to_numpy()))
    return len(keys(left, left_columns) & keys(right, right_columns))


def audit_training(root):
    """Read only fixed training paths; return aggregate results, never records."""
    root = Path(root)
    frames, missing = {}, []
    for name, path in TRAINING_PATHS.items():
        if (root / path).is_file():
            frames[name] = load_data(root / path)
        else:
            missing.append(name)
    result = {'missing_sources': missing, 'sources': {}, 'cross_source': {}}
    for name, frame in frames.items():
        info = duplicate_summary(frame, ignore_columns=['Unnamed: 0'] if name == 'historical' else [],
                                 url_column='url' if name == 'feb_2026' else None)
        price = 'Price' if name == 'historical' else 'price'
        numeric = numeric_price(frame[price])
        info['price_unparsed_or_null'] = int(numeric.isna().sum())
        info['price_non_positive'] = int(numeric.le(0).sum())
        title = 'title' if name == 'feb_2026' else 'data' if name == 'may_2026' else None
        if title:
            words = frame[title].astype('string')
            info['non_car_keyword_candidates'] = int(words.str.contains(r'\b(?:motorcycle|bike|van|truck|lorry|bus)\b', case=False, na=False).sum())
        result['sources'][name] = info
    if {'historical', 'feb_2026'} <= frames.keys():
        result['cross_source']['historical_feb_shared_make_model_year_keys'] = shared_key_summary(
            frames['historical'], frames['feb_2026'], ['Brand', 'Model', 'YOM'], ['make', 'model', 'yom'])
    return result


if __name__ == '__main__':
    print(json.dumps(audit_training(Path(__file__).resolve().parent.parent), indent=2))
