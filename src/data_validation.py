"""Non-destructive helpers for exploratory data quality checks."""
from pathlib import Path
import json
import hashlib
import re
from urllib.parse import urlsplit

import numpy as np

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


def validate_combined(frame, ledger):
    """Check lineage and partition structure without examining held-out prices."""
    required = {'source_record_id', 'source', 'source_sha256', 'source_row_position',
                'split', 'split_group', 'make', 'model', 'year', 'decision'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Missing combined columns: {sorted(missing)}')
    ledger_required = {'source_record_id', 'decision', 'source', 'source_sha256', 'source_row_position'}
    if ledger_required - set(ledger):
        raise ValueError('Preparation ledger is missing lineage columns')
    checks = []
    def check(name, failures):
        checks.append({'check': name, 'failures': int(failures), 'passed': int(failures) == 0})
    check('duplicate_combined_ids', frame.source_record_id.duplicated().sum())
    check('missing_combined_ids', frame.source_record_id.isna().sum())
    check('duplicate_ledger_ids', ledger.source_record_id.duplicated().sum())
    check('invalid_source', (~frame.source.isin(['historical', 'feb_2026'])).sum())
    check('non_candidate_in_combined', (~frame.decision.eq('candidate')).sum())
    check('invalid_split', (~frame['split'].isin(['train', 'validation', 'test'])).sum())
    check('missing_split_groups', frame.split_group.isna().sum())
    check('groups_crossing_splits', frame.groupby('split_group')['split'].nunique().gt(1).sum())
    expected = ledger.loc[ledger.decision.eq('candidate'), 'source_record_id']
    check('candidate_id_set_mismatch', len(set(expected) ^ set(frame.source_record_id)))
    actual_lineage = frame[['source_record_id','source','source_sha256','source_row_position']]
    expected_lineage = ledger.loc[ledger.decision.eq('candidate'), actual_lineage.columns]
    check('lineage_record_mismatch', len(set(map(tuple, actual_lineage.to_numpy())) ^
                                           set(map(tuple, expected_lineage.to_numpy()))))
    return pd.DataFrame(checks)


def overlap_summary(frame):
    """Find potential split leakage using features, never held-out target values.

    Canonical make/model/year is a deliberately weak grouping key. A complete
    matching feature signature is stronger but still not verified vehicle ID.
    """
    keys = frame[['make','model']].astype('string').apply(
        lambda s: s.str.casefold().str.replace(r'[^a-z0-9]', '', regex=True))
    keys['year'] = pd.to_numeric(frame.year, errors='coerce').astype('Int64').astype('string')
    complete = keys.notna().all(axis=1) & keys.ne('').all(axis=1)
    keys = keys.loc[complete].copy()
    keys['split'] = frame.loc[complete, 'split']
    canonical_cross = keys.groupby(['make','model','year'])['split'].nunique().gt(1).sum()
    features = ['make','model','year','engine_cc','mileage_km','transmission','fuel_type','location']
    signatures = frame[features + ['source','split']].dropna(subset=features)
    groups = signatures.groupby(features, dropna=False)
    return pd.Series({
        'canonical_model_year_groups_crossing_splits': int(canonical_cross),
        'complete_feature_signatures_repeated': int(groups.size().gt(1).sum()),
        'complete_feature_signatures_crossing_sources': int(groups.source.nunique().gt(1).sum()),
        'complete_feature_signatures_crossing_splits': int(groups['split'].nunique().gt(1).sum()),
    }, name='groups')


def training_quality_flags(train, *, as_of_year):
    """Return review flags, not deletion rules. Requires training-only records.

    The stated passenger-car review thresholds are explicit heuristics; they
    are not inferred from holdout data and do not establish a correct value.
    """
    if not train['split'].eq('train').all():
        raise ValueError('Quality EDA must use the training partition only')
    n = train[['price_lkr','year','engine_cc','mileage_km']].apply(pd.to_numeric, errors='coerce')
    return pd.DataFrame({
        'invalid_price': n.price_lkr.isna() | n.price_lkr.le(0) | n.price_lkr.isin([float('inf'), -float('inf')]),
        'price_outside_review_range_100k_to_100m': n.price_lkr.lt(100_000) | n.price_lkr.gt(100_000_000),
        'invalid_year': n.year.isna() | n.year.lt(1886) | n.year.gt(as_of_year) | n.year.mod(1).ne(0),
        'engine_outside_review_range_1_to_10000_cc': n.engine_cc.le(0) | n.engine_cc.gt(10_000),
        'mileage_outside_review_range_0_to_1m_km': n.mileage_km.lt(0) | n.mileage_km.gt(1_000_000),
        'zero_mileage_requires_review': n.mileage_km.eq(0),
        'condition_not_used': train.condition.notna() & ~train.condition.eq('used'),
    }, index=train.index)


def advertisement_hash(url=None, *, platform=None, ad_id=None):
    """Privacy-preserving identity; strip URL queries/fragments, never fetch."""
    if isinstance(url, str):
        try:
            parsed = urlsplit(url.strip())
        except ValueError:
            parsed = urlsplit('')
        if parsed.scheme.lower() in {'http', 'https'} and parsed.netloc:
            host = parsed.netloc.casefold().removeprefix('www.')
            key = 'url:' + host + parsed.path.rstrip('/')
            return hashlib.sha256(key.encode()).hexdigest()
    if isinstance(platform, str) and platform.strip() and isinstance(ad_id, (str, int)) and str(ad_id).strip():
        return hashlib.sha256(f'id:{str(platform).casefold()}:{ad_id}'.encode()).hexdigest()
    return None


def adapt_november_listings(records, *, known_makes, as_of_year):
    """Map the observed structured listing schema under the frozen protocol.

    Make is read from the explicit manufacturer prefix in structured `model`,
    never from free-text title. priceLkr/mileageKm have explicit units. Engine
    and transmission are absent in this schema and stay missing. No aggregate
    model summaries, seller fields or personal contact values are returned.
    """
    makes = sorted({str(v).strip().casefold() for v in known_makes if pd.notna(v)}, key=len, reverse=True)
    rows = []
    def number(value):
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            return float(value) if np.isfinite(value) else np.nan
        return np.nan
    def text(value):
        return re.sub(r'\s+', ' ', value).strip().casefold() if isinstance(value, str) and value.strip() else None
    for pos, record in enumerate(records):
        structured = text(record.get('model'))
        make = next((m for m in makes if structured and structured.startswith(m + ' ')), None)
        model = structured[len(make):].strip() if make else None
        price = number(record.get('priceLkr'))
        year = number(record.get('modelYear'))
        mileage = number(record.get('mileageKm'))
        if not 0 <= mileage <= 1_000_000:
            mileage = np.nan
        condition = text(record.get('condition'))
        reasons = []
        if not make or not model:
            reasons.append('missing_structured_make_or_model')
        if not np.isfinite(year) or not year.is_integer() or not 1886 <= year <= as_of_year:
            reasons.append('invalid_or_missing_year')
        if not np.isfinite(price) or not 100_000 <= price <= 100_000_000:
            reasons.append('price_requires_confirmation')
        if condition is not None and condition != 'used':
            reasons.append('known_condition_not_used')
        rows.append({
            'external_record_id': f'nov:{pos}', 'source_row_position': pos,
            'platform': text(record.get('platform')), 'make': make, 'model': model,
            'year': year, 'engine_cc': np.nan, 'mileage_km': mileage,
            'fuel_type': text(record.get('fuel')), 'transmission': np.nan,
            'location': text(record.get('district')), 'condition': condition,
            'price_lkr': price, 'publisher_price_status': text(record.get('priceStatus')),
            'advertisement_hash': advertisement_hash(record.get('url'), platform=record.get('platform'), ad_id=record.get('id')),
            'decision': 'review' if reasons else 'eligible', 'reasons': '|'.join(reasons),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('No individual November listing records available')
    valid_identity = frame.advertisement_hash.notna()
    conflicts = frame.loc[valid_identity].groupby('advertisement_hash').price_lkr.nunique(dropna=False)
    conflicting = frame.advertisement_hash.isin(conflicts[conflicts.gt(1)].index)
    repeated = valid_identity & frame.advertisement_hash.duplicated(keep='first')
    frame.loc[conflicting, 'decision'] = 'review'
    frame.loc[conflicting, 'reasons'] = frame.loc[conflicting, 'reasons'].map(lambda s: '|'.join(filter(None, [s,'conflicting_advertisement_prices'])))
    frame.loc[repeated & ~conflicting, 'decision'] = 'duplicate'
    frame.loc[repeated & ~conflicting, 'reasons'] = 'repeated_advertisement_identity'
    return frame


def external_overlap_status(external, existing, *, known_advertisement_hashes=()):
    """Feature-only overlap candidates; a non-match is not proven independence."""
    def keys(frame):
        result = []
        for row in frame[['make','model','year','mileage_km']].itertuples(index=False):
            make = re.sub(r'[^a-z0-9]', '', str(row.make).casefold()) if pd.notna(row.make) else ''
            model = re.sub(r'[^a-z0-9]', '', str(row.model).casefold()) if pd.notna(row.model) else ''
            year = pd.to_numeric(row.year, errors='coerce')
            mileage = pd.to_numeric(row.mileage_km, errors='coerce')
            if make and model and pd.notna(year) and pd.notna(mileage) and 0 <= mileage <= 1_000_000:
                result.append((make,model,float(year),float(mileage)))
            else:
                result.append(None)
        return result
    existing_keys = set(keys(existing)) - {None}
    hashes = set(known_advertisement_hashes) - {None}
    statuses = []
    for identity, key in zip(external.advertisement_hash, keys(external)):
        if identity is not None and pd.notna(identity) and identity in hashes:
            status = 'advertisement_identity_match'
        elif key is not None and key in existing_keys:
            status = 'possible_vehicle_key_match'
        elif key is not None and pd.notna(identity):
            status = 'no_detected_overlap'
        else:
            status = 'overlap_unassessed'
        statuses.append(status)
    return pd.Series(statuses, index=external.index, name='overlap_status')


if __name__ == '__main__':
    print(json.dumps(audit_training(Path(__file__).resolve().parent.parent), indent=2))
