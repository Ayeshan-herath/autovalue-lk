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
from src.preprocessing import grouped_splits
from src.preprocessing import fit_model_preprocessing, VehicleFeatureCleaner
from src.data_validation import advertisement_hash, adapt_november_listings, external_overlap_status
from src.data_validation import validate_combined, overlap_summary, training_quality_flags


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


def validation_fixture():
    row = {'source_record_id': 'a', 'source': 'historical', 'source_sha256': 'a'*64,
           'source_row_position': 0, 'split': 'train', 'split_group': 'g1', 'decision': 'candidate',
           'make': 'example', 'model': 'model-x', 'year': 2020, 'price_lkr': 2500000,
           'engine_cc': 1000, 'mileage_km': 1000, 'fuel_type': 'petrol',
           'transmission': 'manual', 'location': 'example', 'condition': 'used'}
    return pd.DataFrame([row])


def test_validation_detects_changed_lineage_and_split_leakage():
    frame = validation_fixture()
    ledger = frame[['source_record_id','source','source_sha256','source_row_position','decision']].copy()
    assert validate_combined(frame, ledger).passed.all()
    frame.loc[0, 'source_row_position'] = 999
    checks = validate_combined(frame, ledger).set_index('check')
    assert not checks.loc['lineage_record_mismatch', 'passed']
    leaked = pd.concat([frame, frame.assign(source_record_id='b', split='test')], ignore_index=True)
    checks = validate_combined(leaked, ledger).set_index('check')
    assert checks.loc['groups_crossing_splits', 'failures'] == 1


def test_canonical_alias_risk_is_detected_without_using_targets():
    frame = validation_fixture()
    other = frame.assign(source_record_id='b', source='feb_2026', split='test',
                         split_group='g2', model='Model X', price_lkr=999999999)
    result = overlap_summary(pd.concat([frame, other], ignore_index=True))
    assert result['canonical_model_year_groups_crossing_splits'] == 1
    other['model'] = 'model-x'
    result = overlap_summary(pd.concat([frame, other], ignore_index=True))
    assert result['complete_feature_signatures_crossing_splits'] == 1
    assert result['complete_feature_signatures_crossing_sources'] == 1


def test_quality_flags_review_corruption_without_mutating_training_data():
    frame = validation_fixture().assign(engine_cc=700000000, mileage_km=2000000000, price_lkr=2025)
    before = frame.copy(deep=True)
    flags = training_quality_flags(frame, as_of_year=2026)
    assert flags.iloc[0]['engine_outside_review_range_1_to_10000_cc']
    assert flags.iloc[0]['mileage_outside_review_range_0_to_1m_km']
    assert flags.iloc[0]['price_outside_review_range_100k_to_100m']
    pd.testing.assert_frame_equal(frame, before)
    with pytest.raises(ValueError, match='training partition'):
        training_quality_flags(frame.assign(split='test'), as_of_year=2026)


def test_alias_groups_coalesce_without_promoting_training_rows_to_holdout():
    import hashlib
    frame = pd.DataFrame({'make':['example']*40, 'model':['model-x' + '-'*i for i in range(40)], 'year':[2020]*40})
    legacy_hash = frame.astype(str).apply(lambda row: hashlib.sha256('|'.join(row).encode()).hexdigest(), axis=1)
    legacy_train = legacy_hash.map(lambda key: int(key[:16],16)/16**16 < .70)
    assert legacy_train.any()
    result = grouped_splits(frame)
    assert result.split_group.nunique() == 1
    assert result['split'].eq('train').all()
    assert result.loc[legacy_train,'split'].eq('train').all()


def model_fixture():
    base = validation_fixture().iloc[0].to_dict()
    rows = []
    for i, split in enumerate(['train','train','validation','test']):
        rows.append({**base, 'source_record_id':str(i), 'split_group':str(i), 'split':split,
                     'year':2010+i, 'engine_cc':1000+i*1000, 'mileage_km':10000+i*1000})
    return pd.DataFrame(rows)


def test_model_preprocessing_fits_training_only_and_handles_unseen_categories():
    import numpy as np
    frame = model_fixture()
    frame.loc[2:, 'engine_cc'] = 9999
    frame.loc[2:, 'model'] = 'unseen vehicle'
    frame.loc[2:, 'location'] = None
    before = frame.copy(deep=True)
    prep, matrices, targets, decisions = fit_model_preprocessing(frame, as_of_year=2026)
    stats = prep.named_steps['columns'].named_transformers_['numeric'].named_steps['imputer'].statistics_
    assert stats.tolist() == [2010.5,1500,10500]
    encoder = prep.named_steps['columns'].named_transformers_['categorical'].named_steps['encoder']
    assert 'unseenvehicle' not in encoder.categories_[1]
    assert len({matrix.shape[1] for matrix in matrices.values()}) == 1
    assert all(np.isfinite(matrix.data).all() for matrix in matrices.values())
    assert targets['validation'].index.tolist() == ['2']
    assert all('price_lkr' not in name and 'source' not in name for name in prep.get_feature_names_out())
    assert decisions.decision.eq('model_candidate').all()
    pd.testing.assert_frame_equal(frame, before)


def test_domain_cleaning_preserves_zero_mileage_and_imputes_optional_corruption():
    import numpy as np
    frame = model_fixture()
    frame.loc[0, 'engine_cc'] = 700000000
    frame.loc[0, 'mileage_km'] = 2000000000
    frame.loc[1, 'mileage_km'] = 0
    cleaned = VehicleFeatureCleaner(as_of_year=2026).fit_transform(frame)
    assert np.isnan(cleaned.loc[0,'engine_cc']) and np.isnan(cleaned.loc[0,'mileage_km'])
    assert cleaned.loc[1,'mileage_km'] == 0
    assert set(cleaned.columns) == set(['make','model','year','engine_cc','mileage_km','fuel_type','transmission','location'])


def test_model_row_quarantine_preserves_split_and_ledger():
    frame = model_fixture()
    frame.loc[0, 'condition'] = 'new'
    frame.loc[2, 'price_lkr'] = 2025
    _,matrices,targets,ledger = fit_model_preprocessing(frame,as_of_year=2026)
    assert ledger.decision.tolist() == ['review','model_candidate','review','model_candidate']
    assert ledger['split'].tolist() == frame['split'].tolist()
    assert matrices['train'].shape[0] == len(targets['train']) == 1
    assert matrices['validation'].shape[0] == 0


def test_all_missing_training_optional_features_and_serialization(tmp_path):
    import joblib
    import numpy as np
    frame=model_fixture()
    frame['engine_cc']=np.nan
    frame['location']=None
    prep,matrices,_,_=fit_model_preprocessing(frame,as_of_year=2026)
    path=tmp_path/'preprocessor.joblib'
    joblib.dump(prep,path)
    restored=joblib.load(path)
    result=restored.transform(frame.loc[frame['split'].eq('test')])
    result=result.toarray() if hasattr(result,'toarray') else result
    np.testing.assert_allclose(result,matrices['test'].toarray())


def external_fixture(**changes):
    return {'id':'test-1','platform':'Test','model':'Toyota Vitz','modelYear':2015,
            'priceLkr':2500000,'mileageKm':80000,'condition':'Used','fuel':'Petrol',
            'district':'Example','url':'https://example.test/ads/1','sellerLabel':'private',
            'title':'private free text',**changes}


def test_external_adapter_uses_structured_prefix_and_explicit_units_only():
    result=adapt_november_listings([external_fixture()],known_makes=['toyota'],as_of_year=2026)
    row=result.iloc[0]
    assert row['make']=='toyota' and row['model']=='vitz' and row.price_lkr==2500000
    assert row.decision=='eligible' and pd.isna(row.engine_cc) and pd.isna(row.transmission)
    assert 'title' not in result and 'sellerLabel' not in result and 'url' not in result
    bad=adapt_november_listings([external_fixture(model=None,title='Toyota Vitz')],known_makes=['toyota'],as_of_year=2026)
    assert bad.iloc[0].decision=='review'
    assert 'missing_structured_make_or_model' in bad.iloc[0].reasons


def test_external_price_and_condition_rules_do_not_invent_targets():
    records=[external_fixture(priceLkr=None),external_fixture(id='2',url=None,condition='Brand New'),
             external_fixture(id='3',url=None,priceLkr=1),external_fixture(id='4',url=None,condition=None)]
    result=adapt_november_listings(records,known_makes=['toyota'],as_of_year=2026)
    assert result.decision.tolist()==['review','review','review','eligible']
    assert pd.isna(result.iloc[0].price_lkr)


def test_external_identity_deduplication_and_conflicting_prices():
    result=adapt_november_listings([external_fixture(),external_fixture()],known_makes=['toyota'],as_of_year=2026)
    assert result.decision.tolist()==['eligible','duplicate']
    result=adapt_november_listings([external_fixture(),external_fixture(priceLkr=3000000)],known_makes=['toyota'],as_of_year=2026)
    assert result.decision.eq('review').all()
    assert result.reasons.str.contains('conflicting_advertisement_prices').all()
    assert advertisement_hash('https://www.example.test/ads/1/?x=1')==advertisement_hash('http://example.test/ads/1')


def test_external_overlap_is_feature_only_and_incomplete_linkage_is_unknown():
    external=adapt_november_listings([external_fixture(priceLkr=9000000),
        external_fixture(id='2',url='https://example.test/ads/2',mileageKm=None)],known_makes=['toyota'],as_of_year=2026)
    existing=pd.DataFrame({'make':['Toyota'],'model':['Vitz'],'year':[2015],'mileage_km':[80000]})
    status=external_overlap_status(external,existing)
    assert status.tolist()==['possible_vehicle_key_match','overlap_unassessed']
    status=external_overlap_status(external,existing,known_advertisement_hashes=[external.iloc[1].advertisement_hash])
    assert status.iloc[1]=='advertisement_identity_match'
