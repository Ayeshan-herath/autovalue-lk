"""Price conversion, source mapping and traceable local candidate preparation."""
from decimal import Decimal, InvalidOperation
import re
import hashlib
from pathlib import Path

import pandas as pd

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
    # Conservative grouping key for future split design; not a vehicle identity.
    combined['split_group'] = combined[['make', 'model', 'year']].astype(str).apply(
        lambda row: hashlib.sha256('|'.join(row).encode()).hexdigest(), axis=1)
    # Stable 70/15/15 allocation of groups; row proportions can differ.
    scores = combined['split_group'].map(lambda key: int(key[:16], 16) / 16**16)
    combined['split'] = scores.map(lambda score: 'train' if score < .70 else 'validation' if score < .85 else 'test')
    for folder in ['interim', 'processed']:
        target = (root / 'data' / folder).resolve()
        if not target.is_relative_to(root / 'data'):
            raise ValueError('Output directory resolves outside project data directory')
        target.mkdir(parents=True, exist_ok=True)
    combined.to_csv(root/'data/processed/combined_candidates.csv', index=False)
    ledger.to_csv(root/'data/interim/preparation_ledger.csv', index=False)
    return combined, pd.DataFrame(summary), ledger
