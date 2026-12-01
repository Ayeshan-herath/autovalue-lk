"""Rebuild milestone notebook and audit outputs from locally available training files."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data_loader import load_data
from src.data_validation import missing_values, numeric_price

specs = {
    'historical': ('data/raw/kaggle_historical.csv', 'Kaggle', 'unknown', 'unknown; listing Date is not necessarily collection date'),
    'feb_2026': ('data/raw/riyasewana_feb_2026.csv', 'GitHub / Riyasewana', '2026-02-20', 'filename inferred; scrape_date column available'),
    'may_2026': ('data/raw/riyasewana_may_2026.xlsx', 'GitHub / Riyasewana', '2026-05-29', 'filename inferred; not independently verified'),
}
aliases = {'brand': 'make', 'make': 'make', 'model': 'model', 'yom': 'year', 'data2': 'year', 'engine (cc)': 'engine_cc', 'engine_cc': 'engine_cc', 'gear': 'transmission', 'fuel type': 'fuel_type', 'fuel_type': 'fuel_type', 'millage(km)': 'mileage', 'mileage': 'mileage', 'town': 'location', 'location': 'location', 'price': 'price', 'condition': 'condition', 'date': 'advertisement_date', 'scrape_date': 'collection_date', 'url': 'advertisement_url', 'data': 'listing_title', 'title': 'listing_title', 'data3': 'location_mileage_text'}

frames = {name: load_data(ROOT / s[0]) for name, s in specs.items() if (ROOT / s[0]).is_file()}
inventory, features, miss, summary = [], [], [], []
for name, (path, source, date, status) in specs.items():
    f = ROOT / path
    d = frames.get(name)
    inventory.append(dict(dataset=name, path=path, source=source, available=f.is_file(), rows=len(d) if d is not None else None, columns=len(d.columns) if d is not None else None, collection_date=date, date_verification=status, license_status='unverified', sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else ''))
    if d is None: continue
    for col in d.columns:
        features.append(dict(dataset=name, actual_column=col, dtype=str(d[col].dtype), proposed_name=aliases.get(col.lower(), ''), caveat='provisional; inspect semantics and units'))
    m = missing_values(d).reset_index().rename(columns={'index':'column'})
    m.insert(0, 'dataset', name)
    miss.append(m)
    price = next((c for c in d if c.lower() == 'price'), None)
    num = numeric_price(d[price]) if price else pd.Series(dtype=float)
    summary.append(f"- **{name}**: {len(d):,} rows, {len(d.columns)} columns; {d.duplicated().sum():,} exact duplicate rows; {int(d[price].isna().sum()) if price else 'unknown'} null prices; {int(num.notna().sum())} parsable plain amounts, {int((num <= 0).sum())} non-positive amounts. Parsing does not establish valid currency or unit.")
    if 'url' in d:
        summary.append(f"  Advertisement URL duplicate rows beyond first: {int(d['url'].dropna().duplicated().sum())}.")
external = ROOT/'data/external/vehicles_nov_2026.json'
inventory.append(dict(dataset='nov_2026_external', path='data/external/vehicles_nov_2026.json', source='seyone.dev', available=external.is_file(), rows=None, columns=None, collection_date='2026-11-23', date_verification='source metadata assertion; not independently verified', license_status='unverified', sha256=hashlib.sha256(external.read_bytes()).hexdigest() if external.is_file() else ''))
pd.DataFrame(inventory).to_csv(ROOT/'reports/data_audit/dataset_inventory.csv', index=False)
pd.DataFrame(features, columns=['dataset','actual_column','dtype','proposed_name','caveat']).to_csv(ROOT/'reports/data_audit/feature_compatibility.csv', index=False)
(pd.concat(miss, ignore_index=True) if miss else pd.DataFrame(columns=['dataset','column','missing_count','missing_percent'])).to_csv(ROOT/'reports/data_audit/missing_values.csv', index=False)
extra = ''
if set(specs) <= frames.keys():
    a=frames['historical'][['Brand','Model','YOM']].dropna().astype(str).apply(lambda s:s.str.strip().str.casefold())
    b=frames['feb_2026'][['make','model','yom']].dropna().astype(str).apply(lambda s:s.str.strip().str.casefold()); b.columns=a.columns
    shared=len(set(map(tuple,a.to_numpy())) & set(map(tuple,b.to_numpy())))
    may=frames['may_2026']; may_bad=int(numeric_price(may['price']).isna().sum())
    extra=f'\nHistorical and February have {shared} shared unique make/model/year keys, weak cross-source candidates rather than confirmed duplicate vehicles. May has {may_bad} amounts not parsed by the conservative parser; {int(may["price"].astype("string").str.contains("negotiable",case=False,na=False).sum())} mention negotiable. February contains unusual transmission and fuel categories requiring review. May has {int(may[["data","data2"]].isna().any(axis=1).sum())} rows missing title or year; title does not establish a separately validated make and model.\n'
(ROOT/'reports/data_audit/data_quality_summary.md').write_text('# Data quality audit\n\nMeasured on available training files only. Counts are descriptive, not cleaning decisions.\n\n'+'\n'.join(summary)+'\n'+extra+'\nHistorical price values appear on a different scale from the February amounts; source units are unverified. May fields contain combined text and require semantic investigation. Exact duplicate counts include all columns, including identifiers. Cross-source matches are candidates only. Collection dates are inferred from filenames except where supported by file metadata; all reuse permissions remain unverified. See notebook for detailed results. November labels and distributions were not inspected.\n', encoding='utf-8')

nb = nbf.v4.new_notebook()
def md(s): nb.cells.append(nbf.v4.new_markdown_cell(s))
def code(s): nb.cells.append(nbf.v4.new_code_cell(s))
md('# 01 Data understanding\n\n## 1. Introduction\nInspect each candidate independently before integration. No rows are removed, datasets merged, or models trained. Results depend on the files available locally; absence is not evidence of suitability.')
md('## 2. Environment setup\nPaths work from the repository root or notebooks directory.')
code("from pathlib import Path\nimport sys, hashlib\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import display\nROOT = Path.cwd().resolve()\nif not (ROOT / 'src').is_dir(): ROOT = ROOT.parent\nassert (ROOT / 'src').is_dir(), 'Launch from the repository root or notebooks directory'\nsys.path.insert(0, str(ROOT))\nfrom src.data_loader import load_data\nfrom src.data_validation import missing_values, numeric_price\npd.set_option('display.max_columns', 30)")
md('## 3. Dataset loading\nOnly the training files are loaded. The evaluation file is checked by size and hash without reading its records into an analysis frame.')
code("paths = {'historical': ROOT/'data/raw/kaggle_historical.csv', 'feb_2026': ROOT/'data/raw/riyasewana_feb_2026.csv', 'may_2026': ROOT/'data/raw/riyasewana_may_2026.xlsx'}\nframes = {}\nfor name, path in paths.items():\n    if path.exists(): frames[name] = load_data(path)\n    else: print(name, 'MISSING:', path)\nevaluation = ROOT/'data/external/vehicles_nov_2026.json'\nprint('External integrity:', {'exists': evaluation.exists(), 'bytes': evaluation.stat().st_size if evaluation.exists() else None, 'sha256': hashlib.sha256(evaluation.read_bytes()).hexdigest() if evaluation.exists() else None})")
md('## 4. Dataset overview\nSamples omit contact, free-text details, URLs and image links to limit exposure of personal information. Excel sheet names are shown separately.')
code("for name, df in frames.items():\n    print('\\n', name, 'shape', df.shape, 'memory bytes', df.memory_usage(deep=True).sum(), 'format', paths[name].suffix)\n    print('columns and types:', df.dtypes.to_dict())\n    if paths[name].suffix == '.xlsx': print('sheets:', pd.ExcelFile(paths[name]).sheet_names)\n    safe = df.drop(columns=[c for c in df if any(x in c.lower() for x in ['contact','details','url','image'])])\n    display(safe.head(), safe.tail())")
md('## 5. Missing values\nNulls are measured as loaded. Empty strings and sentinel values need separate investigation. Essential fields here are make, model and year where separately available; absence of a column is reported as unknown, not zero missing. A positive parsed amount is only a provisional price check.')
code("essential = {'historical':['Brand','Model','YOM'], 'feb_2026':['make','model','yom'], 'may_2026':['data','data2']}\nfor name, df in frames.items():\n    print('\\n', name); m=missing_values(df); display(m)\n    print('Entirely missing:', m.index[m.missing_count.eq(len(df))].tolist())\n    cols=essential[name]; print('Rows missing available essential fields:', int(df[cols].isna().any(axis=1).sum()), '; May make/model only embedded in title')\n    pc=next((c for c in df if c.lower()=='price'),None)\n    print('Missing or non-positive/unparsed price (provisional):', int((numeric_price(df[pc]).isna() | numeric_price(df[pc]).le(0)).sum()) if pc else 'unknown')\n    m.missing_percent.sort_values().plot.barh(figsize=(8, max(3,len(m)*.25)), title=name+' missing values (%)'); plt.tight_layout(); plt.show()")
md('## 6. Duplicate analysis\nExact duplicates use all columns. Repeated titles and matching make/model/year are only candidates; a vehicle can legitimately share those attributes. Missing identifiers are excluded. No records are removed.')
code("for name, df in frames.items():\n    print(name, 'exact duplicates:', df.duplicated().sum())\n    for col in df.columns:\n        if col.lower() in ['url','id','advertisement_id','title','data']:\n            print(col, 'repeated values beyond first:', df[col].dropna().duplicated().sum())\nif {'historical','feb_2026'} <= frames.keys():\n    a=frames['historical'][['Brand','Model','YOM']].dropna().astype(str).apply(lambda s:s.str.strip().str.casefold())\n    b=frames['feb_2026'][['make','model','yom']].dropna().astype(str).apply(lambda s:s.str.strip().str.casefold()); b.columns=a.columns\n    print('Historical unique make/model/year keys also in February:', len(set(map(tuple,a.to_numpy())) & set(map(tuple,b.to_numpy()))), '(weak candidates, not confirmed duplicates)')\nprint('May cross-source matching requires extracting and validating title fields; no reliable ad URL in workbook.')")
md('## 7. Vehicle category analysis\nOnly existing fields are counted. Title keyword matches are indicative, not a validated classification; passenger-car scope needs manual review.')
code("categories={'historical':['Brand','Model','YOM','Fuel Type','Gear','Condition','Town'], 'feb_2026':['make','model','yom','fuel_type','gear','location','title'], 'may_2026':['data','data2','data3']}\nfor name,df in frames.items():\n    print('\\n',name)\n    for col in categories[name]:\n        if col in df: print(col, 'distinct',df[col].nunique(), 'top values:',df[col].value_counts().head(10).to_dict())\n    title=next((c for c in ['title','data'] if c in df),None)\n    if title:\n        for term in ['motorcycle','bike','van','truck','lorry','bus']:\n            print(term, 'title matches:', int(df[title].astype('string').str.contains(term, case=False, na=False).sum()))")
md('## 8. Price understanding (training data only)\nParsing recognizes numeric values and an optional Rs prefix, not lakh/million units or arbitrary strings. Amounts are shown in their original numeric scale; do not compare or convert without verified units. Percentiles describe parsed amounts, including non-positive values; they are not outlier thresholds.')
code("for name,df in frames.items():\n    col=next((c for c in df if c.lower()=='price'),None)\n    if not col: print(name,'price column unavailable'); continue\n    raw=df[col]; n=numeric_price(raw); s=raw.astype('string')\n    print('\\n',name,'column',col,'dtype',raw.dtype,'missing',raw.isna().sum(),'zero',n.eq(0).sum(),'negative',n.lt(0).sum(),'non-numeric',int((raw.notna() & n.isna()).sum()),'negotiable',s.str.contains('negotiable',case=False,na=False).sum())\n    print('formats (sample):',s.dropna().head(5).tolist()); print('descriptive percentiles:',n.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_dict())\n    print('Potentially unrealistic: inspect non-positive and extreme percentile values; no unverified cutoff applied.')")
md('## 9. Feature compatibility\nProvisional mappings are based on column labels and observed sample structure. Embedded text is not equivalent to an independently validated field. Review units, categories, and missing features before any integration.')
code("display(pd.read_csv(ROOT/'reports/data_audit/feature_compatibility.csv').fillna(''))\nfor name,df in frames.items(): print(name, 'actual columns:',list(df.columns))\nprint('Historical and February share apparent make, model, year, engine, transmission, fuel, mileage, location and price; May has a title, year and price but make/model and location/mileage are embedded in text. Historical price unit is unverified.')")
md('## 10. Collection periods\nHistorical listing dates are not proof of collection dates. February and May dates are inferred from filenames; inspect scrape_date where present. November source metadata states 2026-11-23, a source assertion rather than independent verification.')
code("for name,df in frames.items():\n    for col in ['Date','scrape_date']:\n        if col in df: print(name,col,'range (unparsed strings):',df[col].dropna().astype(str).min(),df[col].dropna().astype(str).max())")
md('## 11. Preliminary suitability\nAssess record counts, price parsability, completeness, scope and duplicate risk above. Historical and February have richer structured fields; May needs text interpretation. Availability and apparent completeness do not establish rights, representativeness, collection date, or fitness for modelling. All reuse permissions remain unverified.')
md('## 12. Independent evaluation protection\nThe November source is held separately as a future independent evaluation candidate. Its labels, feature distributions and aggregates must not guide cleaning thresholds, feature or model selection, or tuning. Verify provenance, overlap and rights before final evaluation.')
md('## 13. Findings and recommendations\nThe above measured outputs and audit files are the evidence. Structured historical and February data are integration candidates after rights, units, dates, vehicle scope and duplicates are resolved; May is a conditional candidate requiring validated extraction. Feasibility remains provisional until those issues and independent evaluation overlap are resolved. Missing datasets must not be inferred from this narrative.')
nb.metadata = {'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'}, 'language_info': {'name':'python'}}
notebook_path = ROOT/'notebooks/01_data_understanding.ipynb'
if notebook_path.exists():
    previous = nbf.read(notebook_path, as_version=4)
    nb.cells.extend(cell for cell in previous.cells
                    if cell.cell_type == 'markdown' and cell.source.startswith('# Milestone 02:'))
nbf.write(nb, notebook_path)
