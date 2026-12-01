import pandas as pd

from src.data_validation import duplicate_summary, shared_key_summary, audit_training


def test_duplicate_summary_distinguishes_rows_index_and_url_conflicts():
    frame = pd.DataFrame({
        'index': [1, 2, 3, 4, 5],
        'url': ['a', 'a', 'a', None, ' '],
        'price': [10, 10, 20, 30, 30],
    })
    result = duplicate_summary(frame, ignore_columns=['index'], url_column='url')
    assert result['exact_duplicate_rows'] == 0
    assert result['duplicates_without_row_index'] == 1
    assert result['repeated_url_rows'] == 2
    assert result['repeated_url_groups'] == 1
    assert result['conflicting_url_groups'] == 1


def test_shared_keys_ignore_incomplete_and_normalize_case():
    left = pd.DataFrame({'make': ['Toyota', None, ''], 'model': ['Vitz'] * 3, 'year': [2020] * 3})
    right = pd.DataFrame({'brand': [' toyota ', ''], 'model': ['VITZ', 'Vitz'], 'year': [2020, 2020]})
    assert shared_key_summary(left, right, ['make', 'model', 'year'], ['brand', 'model', 'year']) == 1


def test_url_conflicts_ignore_row_index():
    frame = pd.DataFrame({'index': [1, 2], 'url': ['same', 'same'], 'price': [10, 10]})
    assert duplicate_summary(frame, ignore_columns=['index'], url_column='url')['conflicting_url_groups'] == 0


def test_missing_sources_do_not_read_external(tmp_path):
    (tmp_path / 'data' / 'external').mkdir(parents=True)
    (tmp_path / 'data' / 'external' / 'vehicles_nov_2026.json').write_text('not JSON')
    result = audit_training(tmp_path)
    assert result['missing_sources'] == ['historical', 'feb_2026', 'may_2026']
    assert result['sources'] == {}


from decimal import Decimal
import pytest

from src.preprocessing import convert_price_lkr


@pytest.mark.parametrize(('value', 'scale', 'expected'), [
    ('Rs. 8,275,000', 'lkr', '8275000'),
    ('100.0', 'lakh_lkr', '10000000'),
    ('25', 'lakh_lkr', '2500000'),
    ('45.5', 'lakh_lkr', '4550000'),
    ('100.0', 'million_lkr', '100000000'),
    ('2.65', 'lakh_lkr', '265000'),
    ('-1', 'lkr', '-1'),
    ('0', 'lkr', '0'),
])
def test_explicit_scale_conversion(value, scale, expected):
    assert convert_price_lkr(value, scale=scale) == Decimal(expected)


@pytest.mark.parametrize('value', [None, True, 'Negotiable', 'Rs. 10 lakh', '1,2', 'NaN', 'inf', ''])
def test_unrecognized_values_are_not_guessed(value):
    assert convert_price_lkr(value, scale='lkr') is None


def test_unknown_scale_rejected():
    with pytest.raises(ValueError, match='scale'):
        convert_price_lkr('100', scale='unknown')


from decimal import Decimal
import pytest

from src.preprocessing import map_record
from src.preprocessing import prepare_source, prepare_datasets


def historical():
    return {'Brand': 'Example', 'Model': 'Test', 'YOM': 2020, 'Engine (cc)': 1000,
            'Gear': 'Automatic', 'Fuel Type': 'Petrol', 'Millage(KM)': 1000,
            'Town': 'Example', 'Condition': 'Used', 'Date': '2020-01-01', 'Price': 45.5,
            'contact': 'private'}


def test_historical_mapping_preserves_record_and_excludes_contact():
    row = historical()
    before = row.copy()
    result = map_record(row, source='historical', source_sha256='a'*64,
                        row_position=3, price_scale='lakh_lkr')
    assert row == before
    assert result['price_lkr'] == Decimal('4550000')
    assert result['make'] == 'Example' and result['listing_date'] == '2020-01-01'
    assert result['source_row_position'] == 3 and result['decision'] == 'review'
    assert 'contact' not in result


def test_feb_mapping_keeps_missing_and_negotiable_unresolved():
    row = {'make': 'Example', 'model': 'Test', 'yom': 2020, 'engine_cc': None,
           'gear': 'Manual', 'fuel_type': 'Petrol', 'mileage': None,
           'location': 'Example', 'scrape_date': '2026-02-20',
           'price': 'Negotiable', 'url': 'private', 'details': 'private'}
    result = map_record(row, source='feb_2026', source_sha256='b'*64,
                        row_position=0, price_scale='lkr')
    assert result['price_lkr'] is None and result['engine_cc'] is None
    assert result['collection_date'] == '2026-02-20'
    assert 'url' not in result and 'details' not in result


def test_rejects_missing_fields_and_unvalidated_sources():
    with pytest.raises(ValueError, match='Missing source columns'):
        map_record({}, source='historical', source_sha256='a'*64, row_position=0, price_scale='lkr')
    with pytest.raises(ValueError, match='Unsupported'):
        map_record({}, source='may_2026', source_sha256='a'*64, row_position=0, price_scale='lkr')
    with pytest.raises(ValueError, match='SHA-256'):
        map_record(historical(), source='historical', source_sha256='x', row_position=0, price_scale='lakh_lkr')


def test_preparation_reconciles_duplicates_and_invalid_rows_without_mutation():
    first = historical()
    frame = pd.DataFrame([{**first, 'Unnamed: 0': 1},
                          {**first, 'Unnamed: 0': 2},
                          {**first, 'Unnamed: 0': 3, 'Price': 'Negotiable'}])
    before = frame.copy(deep=True)
    mapped, ledger = prepare_source(frame, source='historical', source_sha256='a'*64, as_of_year=2026)
    pd.testing.assert_frame_equal(frame, before)
    assert ledger.decision.tolist() == ['candidate', 'duplicate', 'review']
    assert ledger.iloc[1].duplicate_of == ledger.iloc[0].source_record_id
    assert mapped.iloc[0].price_lkr == Decimal('4550000')
    assert 'contact' not in mapped
    assert 'missing_or_invalid_price' in ledger.iloc[2].reasons


def test_conflicting_url_records_go_to_review():
    row = {'make': 'Example', 'model': 'Test', 'yom': 2020, 'engine_cc': '1000',
           'gear': 'Manual', 'fuel_type': 'Petrol', 'mileage': '1,000 km',
           'location': 'Example', 'scrape_date': '2026-02-20', 'url': 'same', 'price': 1000000}
    mapped, ledger = prepare_source(pd.DataFrame([row, {**row, 'price': 2000000}]),
                                    source='feb_2026', source_sha256='b'*64, as_of_year=2026)
    assert ledger.decision.tolist() == ['review', 'review']
    assert ledger.reasons.str.contains('conflicting_advertisement_url').all()
    assert mapped.mileage_km.tolist() == [1000, 1000]


def test_invalid_year_or_target_is_reviewed_instead_of_silently_dropped():
    frame = pd.DataFrame([{**historical(), 'YOM': 2020.5},
                          {**historical(), 'YOM': 2027},
                          {**historical(), 'Price': 0}])
    mapped, ledger = prepare_source(frame, source='historical', source_sha256='a'*64, as_of_year=2026)
    assert len(mapped) == len(frame) == len(ledger)
    assert ledger.decision.eq('review').all()
    assert ledger.reasons.tolist() == ['invalid_or_missing_year', 'invalid_or_missing_year', 'missing_or_invalid_price']


def test_combined_pipeline_keeps_same_vehicle_keys_and_excludes_may(tmp_path):
    raw = tmp_path/'data/raw'
    raw.mkdir(parents=True)
    pd.DataFrame([historical(), {**historical(), 'Price': 25}]).to_csv(raw/'kaggle_historical.csv', index=False)
    feb = {'make': 'Example', 'model': 'Test', 'yom': 2020, 'engine_cc': '1000',
           'gear': 'Manual', 'fuel_type': 'Petrol', 'mileage': '1000',
           'location': 'Example', 'scrape_date': '2026-02-20', 'url': 'private', 'price': 1000000}
    pd.DataFrame([feb]).to_csv(raw/'riyasewana_feb_2026.csv', index=False)
    pd.DataFrame({'data': ['Example Test Car'], 'price': ['Rs. 1000000']}).to_excel(raw/'riyasewana_may_2026.xlsx', index=False)
    result, summary, ledger = prepare_datasets(tmp_path, as_of_year=2026)
    assert len(result) == 3 and len(ledger) == 4
    assert result.split_group.nunique() == 1
    assert result['split'].nunique() == 1
    assert set(result['split']) <= {'train', 'validation', 'test'}
    assert summary.input_rows.sum() == summary[['candidate', 'duplicate', 'review']].to_numpy().sum()
    assert not result.source.eq('may_2026').any()
    first_output = (tmp_path/'data/processed/combined_candidates.csv').read_bytes()
    prepare_datasets(tmp_path, as_of_year=2026)
    assert (tmp_path/'data/processed/combined_candidates.csv').read_bytes() == first_output
    assert 'private' not in first_output.decode()
