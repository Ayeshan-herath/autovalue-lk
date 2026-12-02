"""Price conversion, source mapping and traceable local candidate preparation."""
from decimal import Decimal, InvalidOperation
import re
import hashlib
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.data_loader import load_data
from src.data_validation import TRAINING_PATHS

_SCALE_TO_LKR = {
    'lkr': Decimal('1'),
    'lakh_lkr': Decimal('100000'),
    'million_lkr': Decimal('1000000'),
}
_AMOUNT = re.compile(r'^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$')


def convert_price_lkr(value, *, scale):
    """Return an exact Decimal in LKR, or None for an unparseable amount.

    The caller must supply a documented scale: ``lkr``, ``lakh_lkr`` or
    ``million_lkr``. A leading Rs/Rs. is accepted. Labels such as negotiable
    and amounts containing their own unit text are deliberately not inferred.
    This helper does not filter zero or negative amounts.
    """
    if scale not in _SCALE_TO_LKR:
        raise ValueError('scale must be lkr, lakh_lkr, or million_lkr')
    if value is None or isinstance(value, bool):
        return None
    text = re.sub(r'^rs\.?\s*', '', str(value).strip(), flags=re.IGNORECASE)
    if not _AMOUNT.fullmatch(text):
        return None
    try:
        return Decimal(text.replace(',', '')) * _SCALE_TO_LKR[scale]
    except InvalidOperation:
        return None


MAPPINGS = {
    'historical': {
        'make': 'Brand', 'model': 'Model', 'year': 'YOM',
        'engine_cc': 'Engine (cc)', 'transmission': 'Gear',
        'fuel_type': 'Fuel Type', 'mileage_km': 'Millage(KM)',
        'location': 'Town', 'condition': 'Condition', 'listing_date': 'Date',
    },
    'feb_2026': {
        'make': 'make', 'model': 'model', 'year': 'yom',
        'engine_cc': 'engine_cc', 'transmission': 'gear',
        'fuel_type': 'fuel_type', 'mileage_km': 'mileage',
        'location': 'location', 'collection_date': 'scrape_date',
    },
}


def map_record(record, *, source, source_sha256, row_position, price_scale):
    """Map a single supplied record and mark it for review, without mutation.

    Row positions are zero-based data rows in the source file. The checksum is
    supplied by the caller and must be computed from the original source file.
    No personal contact, free text, or advertisement URL is copied. Values
    other than price are not normalized, validated, or interpreted here.
    """
    if source not in MAPPINGS:
        raise ValueError('Unsupported or unvalidated source mapping')
    if not isinstance(source_sha256, str) or not re.fullmatch(r'[a-fA-F0-9]{64}', source_sha256):
        raise ValueError('source_sha256 must be a SHA-256 hex digest')
    if isinstance(row_position, bool) or not isinstance(row_position, int) or row_position < 0:
        raise ValueError('row_position must be a non-negative integer')
    price_column = 'Price' if source == 'historical' else 'price'
    required = set(MAPPINGS[source].values()) | {price_column}
    missing = sorted(required - record.keys())
    if missing:
        raise ValueError(f'Missing source columns: {", ".join(missing)}')
    mapped = {target: record[column] for target, column in MAPPINGS[source].items()}
    price = convert_price_lkr(record[price_column], scale=price_scale)
    mapped.update({
        'price_lkr': price,
        'source': source,
        'source_sha256': source_sha256.lower(),
        'source_row_position': row_position,
        'mapping_version': '0.1-fixture',
        'price_scale': price_scale,
        'decision': 'review',
    })
    return mapped


def _text(value):
    if value is None or pd.isna(value):
        return None
    value = re.sub(r'\s+', ' ', str(value)).strip().casefold()
    return None if value in {'', 'unknown', 'nan', 'n/a', '-'} else value


def _number(value, unit=''):
    text = _text(value)
    if text is None:
        return None
    if unit:
        text = re.sub(r'\s*' + re.escape(unit) + r'$', '', text).strip()
    if not _AMOUNT.fullmatch(text):
        return None
    number = float(text.replace(',', ''))
    return number if number >= 0 else None


def prepare_source(frame, *, source, source_sha256, as_of_year):
    """Return mapped rows and a reconciled decision ledger; never mutate input.

    Historical and February records can become candidates after structural
    checks. Candidate status is not a confirmed passenger-car classification
    or permission to publish. May records remain under review until extraction
    has been validated. Only identical source records are deduplicated.
    """
    if source not in TRAINING_PATHS:
        raise ValueError('Only the three candidate training sources are supported')
    if frame.empty:
        raise ValueError(f'Source dataset is empty: {source}')
    if not re.fullmatch(r'[a-fA-F0-9]{64}', source_sha256):
        raise ValueError('Invalid source checksum')
    if not isinstance(as_of_year, int) or as_of_year < 1886:
        raise ValueError('Supply a valid as_of_year')
    records, ledger = [], []
    seen = {}
    conflicting_urls = set()
    if source == 'feb_2026':
        if 'url' not in frame:
            raise ValueError('Missing source column: url')
        distinct = frame.drop_duplicates()
        urls = distinct['url'].astype('string').str.strip()
        counts = urls[urls.notna() & urls.ne('')].value_counts()
        conflicting_urls = set(counts[counts.gt(1)].index)
    for pos, raw in enumerate(frame.to_dict('records')):
        source_id = f'{source}:{source_sha256[:12]}:{pos}'
        reasons = []
        duplicate_of = None
        # Equality over source values, ignoring only the exported historical row index.
        content = tuple((key, None if pd.isna(value) else str(value))
                        for key, value in raw.items()
                        if not (source == 'historical' and key == 'Unnamed: 0'))
        if content in seen:
            duplicate_of = seen[content]
        else:
            seen[content] = source_id
        if source == 'may_2026':
            mapped = {'source': source, 'source_sha256': source_sha256,
                      'source_row_position': pos}
            reasons.append('unvalidated_title_and_combined_field_extraction')
        else:
            scale = 'lakh_lkr' if source == 'historical' else 'lkr'
            mapped = map_record(raw, source=source, source_sha256=source_sha256,
                                row_position=pos, price_scale=scale)
            for col in ['make', 'model', 'transmission', 'fuel_type', 'location', 'condition']:
                mapped[col] = _text(mapped.get(col))
            year = _number(mapped['year'])
            mapped['year'] = int(year) if year is not None and year.is_integer() else None
            if mapped['year'] is None or not 1886 <= mapped['year'] <= as_of_year:
                reasons.append('invalid_or_missing_year')
            for col in ['make', 'model']:
                if mapped[col] is None:
                    reasons.append('missing_' + col)
            if mapped['price_lkr'] is None or mapped['price_lkr'] <= 0:
                reasons.append('missing_or_invalid_price')
            for col, unit in [('mileage_km', 'km'), ('engine_cc', 'cc')]:
                mapped[col] = _number(mapped.get(col), unit)
            for col, allowed in [('transmission', {'automatic', 'manual'}),
                                 ('fuel_type', {'petrol', 'diesel', 'hybrid', 'electric'})]:
                if mapped[col] is not None and mapped[col] not in allowed:
                    reasons.append('unrecognized_' + col)
            if source == 'feb_2026' and str(raw['url']).strip() in conflicting_urls:
                reasons.append('conflicting_advertisement_url')
            mapped['mapping_version'] = '1.0-candidate'
            mapped['scope_status'] = 'passenger_car_scope_not_individually_verified'
            mapped['reuse_status'] = 'unverified'
        decision = 'duplicate' if duplicate_of is not None else 'review' if reasons else 'candidate'
        mapped.update(source_record_id=source_id, decision=decision)
        records.append(mapped)
        ledger.append({'source_record_id': source_id, 'source': source,
                       'source_sha256': source_sha256, 'source_row_position': pos,
                       'decision': decision, 'reasons': '|'.join(reasons),
                       'duplicate_of': duplicate_of})
    return pd.DataFrame(records), pd.DataFrame(ledger)


def prepare_datasets(root, *, as_of_year):
    """Write local candidates and the row ledger to ignored data directories.

    Reads fixed training paths only. Validation completes before outputs are
    written. A repeated run deterministically replaces only these outputs.
    """
    root = Path(root).resolve()
    mapped, ledgers, summary = [], [], []
    for source, relative in TRAINING_PATHS.items():
        path = root / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = load_data(path)
        staged, ledger = prepare_source(frame, source=source, source_sha256=digest,
                                        as_of_year=as_of_year)
        assert len(ledger) == len(frame)
        mapped.append(staged)
        ledgers.append(ledger)
        counts = ledger.decision.value_counts()
        summary.append({'source': source, 'input_rows': len(frame),
                        **{s: int(counts.get(s, 0)) for s in ['candidate', 'duplicate', 'review']}})
    staged = pd.concat(mapped, ignore_index=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    combined = staged.loc[staged.decision.eq('candidate')].copy()
    combined['year'] = combined['year'].astype('Int64')
    combined[['split_group', 'split']] = grouped_splits(combined)
    for folder in ['interim', 'processed']:
        target = (root / 'data' / folder).resolve()
        if not target.is_relative_to(root / 'data'):
            raise ValueError('Output directory resolves outside project data directory')
        target.mkdir(parents=True, exist_ok=True)
    combined.to_csv(root/'data/processed/combined_candidates.csv', index=False)
    ledger.to_csv(root/'data/interim/preparation_ledger.csv', index=False)
    return combined, pd.DataFrame(summary), ledger


def grouped_splits(frame):
    """Coalesce punctuation aliases without moving former training rows out.

    Retain the original 70/15/15 hash proposal, then assign every canonical
    group to its earliest development partition (train, validation, test).
    These are conservative model/year groups, not verified vehicle identities.
    """
    original = frame[['make','model','year']].astype(str).apply(
        lambda row: hashlib.sha256('|'.join(row).encode()).hexdigest(), axis=1)
    scores = original.map(lambda key: int(key[:16], 16) / 16**16)
    priority = scores.map(lambda s: 0 if s < .70 else 1 if s < .85 else 2)
    canonical = frame[['make','model']].astype('string').apply(
        lambda s: s.str.casefold().str.replace(r'[^a-z0-9]', '', regex=True))
    canonical['year'] = frame['year'].astype('Int64').astype(str)
    groups = canonical.apply(lambda row: hashlib.sha256('|'.join(row).encode()).hexdigest(), axis=1)
    priority = priority.groupby(groups).transform('min')
    return pd.DataFrame({'split_group': groups,
                         'split': priority.map({0:'train', 1:'validation', 2:'test'})}, index=frame.index)


NUMERIC_FEATURES = ['year', 'engine_cc', 'mileage_km']
CATEGORICAL_FEATURES = ['make', 'model', 'fuel_type', 'transmission', 'location']
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def model_row_decisions(frame, *, as_of_year):
    """Park records needing target/scope confirmation, without changing splits.

    The LKR 100k–100m range is the provisional EDA review range, not a claim
    of a valid market-price boundary. Unknown condition is retained explicitly;
    this does not verify that the vehicle is used or in passenger-car scope.
    """
    required = set(MODEL_FEATURES + ['price_lkr','condition','split','split_group','source_record_id'])
    if required - set(frame.columns):
        raise ValueError(f'Missing preprocessing columns: {sorted(required - set(frame.columns))}')
    if frame.source_record_id.isna().any() or frame.source_record_id.duplicated().any():
        raise ValueError('Unique source record identifiers are required')
    if not frame['split'].isin(['train','validation','test']).all():
        raise ValueError('Invalid split assignment')
    if 'source' in frame and not frame.source.isin(['historical','feb_2026']).all():
        raise ValueError('Only historical and February candidates are supported')
    if frame.split_group.isna().any() or frame.groupby('split_group')['split'].nunique().gt(1).any():
        raise ValueError('Split groups must be present and cannot cross partitions')
    price = pd.to_numeric(frame.price_lkr, errors='coerce')
    year = pd.to_numeric(frame.year, errors='coerce')
    flags = pd.DataFrame({
        'price_requires_confirmation': ~np.isfinite(price) | ~price.between(100_000,100_000_000),
        'year_requires_confirmation': ~np.isfinite(year) | ~year.between(1886,as_of_year) | year.mod(1).ne(0),
        'known_condition_not_used': frame.condition.map(_text).notna() & frame.condition.map(_text).ne('used'),
        'missing_make_or_model': frame.make.map(lambda v: not re.sub(r'[^a-z0-9]', '', _text(v) or '')) |
                                 frame.model.map(lambda v: not re.sub(r'[^a-z0-9]', '', _text(v) or '')),
    }, index=frame.index)
    decisions = frame[['source_record_id','split','split_group']].copy()
    decisions['decision'] = np.where(flags.any(axis=1), 'review', 'model_candidate')
    decisions['reasons'] = flags.apply(lambda row: '|'.join(row.index[row]), axis=1)
    return decisions


class VehicleFeatureCleaner(TransformerMixin, BaseEstimator):
    """Select feature columns and apply fixed, documented domain rules.

    No parameters are estimated here. Zero mileage is retained; non-positive
    engines and engine >10,000 cc / mileage >1,000,000 km become missing for
    this provisional passenger-car pipeline. No specification is guessed.
    """
    def __init__(self, *, as_of_year=2026):
        self.as_of_year = as_of_year

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.transform(X)
        return self

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        if set(MODEL_FEATURES) - set(X.columns):
            raise ValueError('All model feature columns must be supplied; optional values may be missing')
        result = X[MODEL_FEATURES].copy()
        for col in NUMERIC_FEATURES:
            result[col] = pd.to_numeric(result[col], errors='coerce').astype(float)
            result.loc[~np.isfinite(result[col]), col] = np.nan
        if (result.year.isna() | ~result.year.between(1886,self.as_of_year) | result.year.mod(1).ne(0)).any():
            raise ValueError('A valid integer manufacturing year is required')
        result.loc[~result.engine_cc.between(1,10_000), 'engine_cc'] = np.nan
        result.loc[~result.mileage_km.between(0,1_000_000), 'mileage_km'] = np.nan
        for col in CATEGORICAL_FEATURES:
            result[col] = result[col].map(_text)
            if col in ['make','model']:
                result[col] = result[col].map(lambda v: re.sub(r'[^a-z0-9]', '', v) if v is not None else None)
                if result[col].isna().any() or result[col].eq('').any():
                    raise ValueError(f'A valid {col} is required')
            result[col] = result[col].astype(object).where(result[col].notna(), np.nan)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        return np.asarray(MODEL_FEATURES, dtype=object)


def build_model_preprocessor(*, as_of_year):
    """Build an unfitted transformer; refit inside folds if cross-validating."""
    numeric = Pipeline([
        ('imputer', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
        ('scaler', StandardScaler()),
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='__missing__', keep_empty_features=True)),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
    ])
    return Pipeline([
        ('clean', VehicleFeatureCleaner(as_of_year=as_of_year)),
        ('columns', ColumnTransformer([
            ('numeric', numeric, NUMERIC_FEATURES),
            ('categorical', categorical, CATEGORICAL_FEATURES),
        ], remainder='drop', sparse_threshold=1.0)),
    ])


def fit_model_preprocessing(frame, *, as_of_year):
    """Fit only training features, then transform fixed validation/test splits.

    Returns the fitted transformer, sparse matrices, aligned LKR targets, and
    a decision ledger. No regression model is fitted and no files are read.
    """
    decisions = model_row_decisions(frame, as_of_year=as_of_year)
    usable = frame.loc[decisions.decision.eq('model_candidate')]
    train = usable.loc[usable['split'].eq('train')]
    if train.empty:
        raise ValueError('No eligible training records remain')
    preprocessor = build_model_preprocessor(as_of_year=as_of_year)
    preprocessor.fit(train[MODEL_FEATURES])
    width = len(preprocessor.get_feature_names_out())
    matrices, targets = {}, {}
    for split in ['train','validation','test']:
        part = usable.loc[usable['split'].eq(split)]
        matrices[split] = (sparse.csr_matrix(preprocessor.transform(part[MODEL_FEATURES]))
                           if len(part) else sparse.csr_matrix((0,width)))
        targets[split] = pd.Series(pd.to_numeric(part.price_lkr).to_numpy(),
                                   index=part.source_record_id, name='price_lkr')
        if not np.isfinite(matrices[split].data).all():
            raise ValueError(f'Non-finite transformed values in {split}')
    return preprocessor, matrices, targets, decisions
