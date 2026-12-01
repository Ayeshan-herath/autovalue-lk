import json
import pytest
import pandas as pd
from src.data_loader import load_data


def test_csv(tmp_path):
    p = tmp_path / 'sample.csv'
    p.write_text('make,year\nToyota,2020\n', encoding='utf-8')
    assert load_data(p).iloc[0].to_dict() == {'make': 'Toyota', 'year': 2020}


def test_excel(tmp_path):
    p = tmp_path / 'sample.xlsx'
    pd.DataFrame({'year': [2020]}).to_excel(p, index=False)
    assert load_data(p)['year'].tolist() == [2020]


def test_json_nested_and_root(tmp_path):
    p = tmp_path / 'sample.json'
    p.write_text(json.dumps({'data': {'items': [{'make': 'Toyota'}]}}), encoding='utf-8')
    assert load_data(p, records_key='data.items')['make'].tolist() == ['Toyota']
    p.write_text('[{"make":"Honda"}]', encoding='utf-8')
    assert load_data(p)['make'].tolist() == ['Honda']


def test_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match='Dataset file not found'):
        load_data(tmp_path / 'missing.csv')


def test_unsupported(tmp_path):
    p = tmp_path / 'sample.txt'
    p.touch()
    with pytest.raises(ValueError, match='Unsupported'):
        load_data(p)
