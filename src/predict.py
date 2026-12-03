"""Guarded local predictions from a trusted, frozen AutoValue LK bundle.

No fitting, dataset access or evaluation occurs here. Joblib files must come
from a trusted local source; protocol hashes check consistency, not security.
Run ``python -m src.predict --example`` or pipe one vehicle JSON object to it.
"""
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from numbers import Real
import argparse
import hashlib
import json
import math
import pickle
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import MODEL_FEATURES, CATEGORICAL_FEATURES

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / 'models/frozen_evaluation_bundle.joblib'
REQUIRED = ('make', 'model', 'year')
OPTIONAL_NUMERIC = ('engine_cc', 'mileage_km')
OPTIONAL_TEXT = ('fuel_type', 'transmission', 'location')
NUMBER = re.compile(r'^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$')


def _text(value, field):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'{field} must be text or null')
    text = re.sub(r'\s+', ' ', value).strip().casefold()
    return None if text in {'', 'unknown', 'nan', 'n/a', '-'} else text


def _number(value, field):
    if value is None or (isinstance(value, str) and not value.strip()):
        return np.nan
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, Real)):
        raise ValueError(f'{field} must be a number or null; booleans and containers are invalid')
    if isinstance(value, str):
        text = value.strip()
        return float(text.replace(',', '')) if NUMBER.fullmatch(text) else np.nan
    return float(value)


class FrozenVehiclePredictor:
    """Load once and reuse for one-vehicle local predictions.

    Required: make/model/year. Other model inputs may be omitted or null.
    Unknown make/model abstention is a wrapper guard, not a redefinition of
    the evaluated pipeline. Known individual categories do not verify a joint
    make/model/year combination or a vehicle's condition/passenger-car scope.
    """
    def __init__(self, bundle_path=DEFAULT_BUNDLE):
        path = Path(bundle_path).resolve()
        if not path.is_file():
            raise FileNotFoundError('Frozen model bundle not found; run notebook 08 first: ' + str(path))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', InconsistentVersionWarning)
                bundle = joblib.load(path)
        except InconsistentVersionWarning as exc:
            raise RuntimeError('Load the model with the scikit-learn version used to freeze it') from exc
        except (OSError, ValueError, EOFError, TypeError, ImportError, pickle.UnpicklingError) as exc:
            raise RuntimeError(f'Could not load the trusted frozen bundle: {exc}') from exc
        if not isinstance(bundle, dict) or not {'pipeline','protocol','protocol_sha256'} <= bundle.keys():
            raise ValueError('Invalid frozen bundle structure')
        protocol = bundle['protocol']
        if not isinstance(protocol, dict):
            raise ValueError('Invalid frozen protocol')
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if digest != bundle['protocol_sha256']:
            raise ValueError('Frozen protocol fingerprint mismatch')
        if protocol.get('version') != 'autovalue-final-evaluation-v1' or protocol.get('selected_model') != 'random_forest_raw':
            raise ValueError('Unsupported frozen model/protocol version')
        if protocol.get('model_features') != MODEL_FEATURES:
            raise ValueError('Frozen model feature schema mismatch')
        if protocol.get('sklearn') != sklearn.__version__:
            raise RuntimeError(f"Frozen model requires scikit-learn {protocol.get('sklearn')}; installed {sklearn.__version__}")
        current_code_hash = hashlib.sha256(Path(__file__).with_name('preprocessing.py').read_bytes()).hexdigest()
        if protocol.get('preprocessing_sha256') != current_code_hash:
            raise ValueError('Preprocessing source differs from the frozen protocol')
        if (protocol.get('year_bounds') != [1886,2026] or
                protocol.get('engine_missing_outside_cc') != [1,10000] or
                protocol.get('mileage_missing_outside_km') != [0,1000000]):
            raise ValueError('Unsupported frozen input rules')
        pipeline = bundle['pipeline']
        if not hasattr(pipeline, 'named_steps') or not {'preprocess','regressor'} <= pipeline.named_steps.keys():
            raise ValueError('Invalid frozen pipeline structure')
        if not isinstance(pipeline.named_steps['regressor'], RandomForestRegressor):
            raise ValueError('Frozen pipeline is not the selected Random Forest')
        check_is_fitted(pipeline.named_steps['regressor'])
        prep = pipeline.named_steps['preprocess']
        check_is_fitted(prep.named_steps['clean'])
        if prep.named_steps['clean'].as_of_year != protocol['year_bounds'][1]:
            raise ValueError('Frozen cleaner year bound mismatch')
        encoder = prep.named_steps['columns'].named_transformers_['categorical'].named_steps['encoder']
        self._categories = {name: set(values) for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_)}
        if pipeline.named_steps['regressor'].n_features_in_ != len(prep.get_feature_names_out()):
            raise ValueError('Frozen estimator and preprocessing widths differ')
        self._pipeline = pipeline
        self._year_bounds = tuple(protocol['year_bounds'])
        self.model_version = f"{protocol['selected_model']}/{digest[:12]}"

    def predict(self, vehicle):
        """Return JSON-safe estimate/support information; raise on invalid input.

        No confidence interval is fabricated. Optional invalid/out-of-domain
        numbers follow the frozen missing-value rules and produce warnings.
        Zero mileage is retained and flagged. Extra fields are rejected.
        """
        if not isinstance(vehicle, Mapping):
            raise ValueError('Supply one vehicle as an object/dictionary')
        extra = set(vehicle) - set(MODEL_FEATURES)
        if extra:
            raise ValueError('Unexpected input fields: ' + ', '.join(sorted(map(str, extra))))
        notes = []
        def note(code, message, field=None):
            notes.append({'code': code, 'field': field, 'message': message})
        row = {name: None for name in MODEL_FEATURES}
        for name in ('make','model'):
            row[name] = _text(vehicle.get(name), name)
            if not row[name] or not re.sub(r'[^a-z0-9]', '', row[name]):
                raise ValueError(f'{name} is required and must contain letters or numbers')
        year = _number(vehicle.get('year'), 'year')
        if not math.isfinite(year) or not year.is_integer() or not self._year_bounds[0] <= year <= self._year_bounds[1]:
            raise ValueError(f'year must be an integer from {self._year_bounds[0]} to {self._year_bounds[1]}')
        row['year'] = int(year)
        for name in OPTIONAL_NUMERIC:
            value = vehicle.get(name)
            row[name] = _number(value, name)
            if value is None or (isinstance(value, str) and not value.strip()):
                note('missing_' + name, 'Missing value uses the frozen training imputation.', name)
        for name in OPTIONAL_TEXT:
            row[name] = _text(vehicle.get(name), name)
            if row[name] is None:
                note('missing_' + name, 'Missing category uses the frozen missing-category handling.', name)
        frame = pd.DataFrame([row], columns=MODEL_FEATURES)
        cleaned = self._pipeline.named_steps['preprocess'].named_steps['clean'].transform(frame)
        for name in OPTIONAL_NUMERIC:
            if pd.isna(cleaned.iloc[0][name]) and not any(n['code'] == 'missing_' + name for n in notes):
                note('ignored_' + name, 'Invalid or out-of-range value is treated as missing by the frozen rules.', name)
        if cleaned.iloc[0].mileage_km == 0:
            note('zero_mileage_review', 'Zero mileage is retained; check that it is not a placeholder.', 'mileage_km')
        unsupported = False
        for name in CATEGORICAL_FEATURES:
            value = cleaned.iloc[0][name]
            if pd.notna(value) and value not in self._categories[name]:
                if name in ('make','model'):
                    unsupported = True
                    note('unseen_' + name, 'No estimate: this category was absent from training.', name)
                else:
                    note('unseen_' + name, 'Unseen category uses the frozen unknown-category handling.', name)
        normalized = {}
        for name, value in cleaned.iloc[0].items():
            normalized[name] = (None if pd.isna(value) else int(value) if name == 'year'
                                else float(value) if name in OPTIONAL_NUMERIC else str(value))
        status = 'unsupported' if unsupported else 'limited_information' if notes else 'provisional'
        estimate = None
        if not unsupported:
            raw = float(self._pipeline.predict(frame)[0])
            if not math.isfinite(raw) or raw <= 0:
                raise RuntimeError('Frozen model returned an invalid price; no estimate was issued')
            estimate = int(round(raw))
        note('prototype_estimate', 'Local prototype asking-price estimate; vehicle scope, condition and make/model combination are not verified.')
        return {'estimate_lkr': estimate, 'currency': 'LKR', 'support_status': status,
                'model_version': self.model_version, 'normalized_input': normalized, 'warnings': notes}


@lru_cache(maxsize=2)
def _load_predictor(path, modified_ns, size):
    # File metadata invalidates the cached loader when the bundle changes.
    return FrozenVehiclePredictor(path)


def predict_vehicle(vehicle, *, bundle_path=DEFAULT_BUNDLE):
    """Convenience function; reuse the loaded model across calls."""
    path = Path(bundle_path).resolve()
    if not path.is_file():
        raise FileNotFoundError('Frozen model bundle not found; run notebook 08 first: ' + str(path))
    stat = path.stat()
    return _load_predictor(str(path), stat.st_mtime_ns, stat.st_size).predict(vehicle)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local frozen AutoValue LK prediction. Pipe a vehicle JSON object on stdin.')
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE, help='Trusted local frozen bundle')
    parser.add_argument('--example', action='store_true', help='Run a fictional vehicle specification for a software demo')
    args = parser.parse_args(argv)
    try:
        vehicle = ({'make':'Toyota','model':'Vitz','year':2015,'engine_cc':1300,
                    'mileage_km':80000,'fuel_type':'Petrol','transmission':'Automatic','location':'Colombo'}
                   if args.example else json.load(sys.stdin))
        result = predict_vehicle(vehicle, bundle_path=args.bundle)
        if args.example:
            result['input_origin'] = 'synthetic_software_demo'
        print(json.dumps(result, allow_nan=False, indent=2))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({'error':str(exc)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
