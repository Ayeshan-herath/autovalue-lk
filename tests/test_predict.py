"""Software-only fixtures; none of these records are project vehicle data."""
from pathlib import Path
import copy
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import build_model_preprocessor, MODEL_FEATURES
from src.predict import FrozenVehiclePredictor, predict_vehicle, main


@pytest.fixture
def bundle_path(tmp_path):
    training = pd.DataFrame([
        {'make':'Toyota','model':'Vitz','year':2015,'engine_cc':1300,'mileage_km':80000,
         'fuel_type':'Petrol','transmission':'Automatic','location':'Colombo'},
        {'make':'Toyota','model':'Vitz','year':2014,'engine_cc':1300,'mileage_km':100000,
         'fuel_type':'Petrol','transmission':'Automatic','location':'Colombo'},
        {'make':'Honda','model':'Fit','year':2016,'engine_cc':1500,'mileage_km':120000,
         'fuel_type':'Hybrid','transmission':'Automatic','location':'Kandy'},
        {'make':'Suzuki','model':'Alto','year':2017,'engine_cc':660,'mileage_km':90000,
         'fuel_type':'Petrol','transmission':'Manual','location':'Colombo'},
    ])
    pipeline = Pipeline([('preprocess',build_model_preprocessor(as_of_year=2026)),
                         ('regressor',RandomForestRegressor(n_estimators=3,max_depth=2,random_state=42))])
    pipeline.fit(training[MODEL_FEATURES],[2500000,2000000,3000000,2200000])
    protocol = {
        'version':'autovalue-final-evaluation-v1','selected_model':'random_forest_raw',
        'model_features':MODEL_FEATURES,'sklearn':sklearn.__version__,
        'preprocessing_sha256':hashlib.sha256(Path('src/preprocessing.py').read_bytes()).hexdigest(),
        'year_bounds':[1886,2026],'engine_missing_outside_cc':[1,10000],
        'mileage_missing_outside_km':[0,1000000],
    }
    digest = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    path = tmp_path/'frozen.joblib'
    joblib.dump({'pipeline':pipeline,'protocol':protocol,'protocol_sha256':digest},path)
    return path


def vehicle(**changes):
    return {'make':'Toyota','model':'Vitz','year':2015,'engine_cc':1300,'mileage_km':80000,
            'fuel_type':'Petrol','transmission':'Automatic','location':'Colombo',**changes}


def test_prediction_matches_frozen_pipeline_and_preserves_input(bundle_path):
    predictor = FrozenVehiclePredictor(bundle_path)
    data = vehicle(make=' TOYOTA ',model='V-itz',engine_cc='1,300',mileage_km='80,000')
    before = copy.deepcopy(data)
    result = predictor.predict(data)
    expected = predictor._pipeline.predict(pd.DataFrame([vehicle()])[MODEL_FEATURES])[0]
    assert result['estimate_lkr'] == int(round(expected))
    assert result['support_status'] == 'provisional'
    assert result['currency'] == 'LKR'
    assert result['normalized_input']['model'] == 'vitz'
    assert data == before
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('changes', [
    {'year':True},{'year':2015.5},{'year':2027},{'year':float('nan')},
    {'make':None},{'model':'???'},{'year':None},{'engine_cc':False},
    {'location':['Colombo']},{'mileage_km':{'value':80000}},
    {'price_lkr':2500000},
])
def test_invalid_inputs_are_rejected(bundle_path, changes):
    predictor = FrozenVehiclePredictor(bundle_path)
    with pytest.raises(ValueError):predictor.predict(vehicle(**changes))


def test_unknown_make_or_model_abstains_without_predicting(bundle_path, monkeypatch):
    predictor = FrozenVehiclePredictor(bundle_path)
    def must_not_predict(*args,**kwargs):raise AssertionError('Unsupported categories must abstain')
    monkeypatch.setattr(predictor._pipeline,'predict',must_not_predict)
    for changes in [{'make':'unseen maker'},{'model':'unseen model'}]:
        result = predictor.predict(vehicle(**changes))
        assert result['estimate_lkr'] is None
        assert result['support_status'] == 'unsupported'


def test_optional_missing_invalid_and_unseen_values_are_reported(bundle_path):
    predictor = FrozenVehiclePredictor(bundle_path)
    imputer = predictor._pipeline.named_steps['preprocess'].named_steps['columns'].named_transformers_['numeric'].named_steps['imputer']
    before = imputer.statistics_.copy()
    result = predictor.predict({'make':'Toyota','model':'Vitz','year':2015})
    assert result['estimate_lkr'] > 0 and result['support_status'] == 'limited_information'
    assert any(n['code']=='missing_engine_cc' for n in result['warnings'])
    result = predictor.predict(vehicle(engine_cc=700000000,mileage_km=2000000000,fuel_type='unseen fuel'))
    codes={n['code'] for n in result['warnings']}
    assert {'ignored_engine_cc','ignored_mileage_km','unseen_fuel_type'} <= codes
    assert result['normalized_input']['engine_cc'] is None
    assert result['normalized_input']['mileage_km'] is None
    json.dumps(result,allow_nan=False)
    zero = predictor.predict(vehicle(mileage_km=0))
    assert zero['normalized_input']['mileage_km']==0
    assert any(n['code']=='zero_mileage_review' for n in zero['warnings'])
    np.testing.assert_array_equal(before,imputer.statistics_)


def test_invalid_model_price_is_never_returned(bundle_path,monkeypatch):
    predictor=FrozenVehiclePredictor(bundle_path)
    monkeypatch.setattr(predictor._pipeline,'predict',lambda X:np.array([-1.]))
    with pytest.raises(RuntimeError,match='invalid price'):predictor.predict(vehicle())


def test_fingerprint_and_source_mismatches_are_rejected(bundle_path):
    bundle=joblib.load(bundle_path)
    bundle['protocol_sha256']='0'*64
    joblib.dump(bundle,bundle_path)
    with pytest.raises(ValueError,match='fingerprint'):FrozenVehiclePredictor(bundle_path)
    bundle['protocol']['preprocessing_sha256']='0'*64
    bundle['protocol_sha256']=hashlib.sha256(json.dumps(bundle['protocol'],sort_keys=True).encode()).hexdigest()
    joblib.dump(bundle,bundle_path)
    with pytest.raises(ValueError,match='Preprocessing source'):FrozenVehiclePredictor(bundle_path)


def test_missing_bundle_and_cli_json(bundle_path,tmp_path,monkeypatch,capsys):
    with pytest.raises(FileNotFoundError,match='notebook 08'):predict_vehicle(vehicle(),bundle_path=tmp_path/'missing.joblib')
    monkeypatch.setattr('sys.stdin',io.StringIO(json.dumps(vehicle())))
    assert main(['--bundle',str(bundle_path)])==0
    assert json.loads(capsys.readouterr().out)['estimate_lkr'] > 0
    monkeypatch.setattr('sys.stdin',io.StringIO('{bad json'))
    assert main(['--bundle',str(bundle_path)])==2
    assert 'error' in json.loads(capsys.readouterr().err)


def test_non_object_and_incompatible_runtime_are_rejected(bundle_path):
    predictor=FrozenVehiclePredictor(bundle_path)
    with pytest.raises(ValueError,match='object/dictionary'):predictor.predict([])
    bundle=joblib.load(bundle_path)
    bundle['protocol']['sklearn']='0.0-test'
    bundle['protocol_sha256']=hashlib.sha256(json.dumps(bundle['protocol'],sort_keys=True).encode()).hexdigest()
    joblib.dump(bundle,bundle_path)
    with pytest.raises(RuntimeError,match='requires scikit-learn'):FrozenVehiclePredictor(bundle_path)
