"""Feature engineering shared by the corpus build and the live forward log."""
import numpy as np, pandas as pd

KW = ['framework', 'dps', 'dynamic purchasing', 'call-off', 'call off', 'below threshold',
      'without competition', 'single source', 'direct award']

def featurize(df, hist):
    """df: lot-level raw rows (same columns as labels.parquet). hist: dict of lookup tables."""
    d = df.copy()
    d['release_date'] = pd.to_datetime(d['release_date'], errors='coerce', utc=True)
    cpv = d['cpv'].astype('string').fillna(d['cpv_lot'].astype('string'))
    d['cpv2'] = cpv.str[:2]; d['cpv3'] = cpv.str[:3]; d['cpv5'] = cpv.str[:5]
    d['has_cpv'] = cpv.notna()
    d['category'] = d['category'].fillna('unknown')
    d['method'] = d['method'].fillna('unknown')
    d['regime_pa2023'] = (d['legal_basis'] == 'UKPGA:2023/54').astype(int)
    d['value'] = pd.to_numeric(d['lot_value'].fillna(d['value_amount']), errors='coerce')
    d['value_missing'] = d['value'].isna().astype(int)
    d['log_value'] = np.log1p(d['value'].fillna(0))
    d['n_lots'] = pd.to_numeric(d['n_lots'], errors='coerce').fillna(1)
    d['n_items'] = pd.to_numeric(d['n_items'], errors='coerce').fillna(0)
    d['n_docs'] = pd.to_numeric(d['n_docs'], errors='coerce').fillna(0)
    d['desc_len'] = pd.to_numeric(d['desc_len'], errors='coerce').fillna(0)
    d['title_len'] = d['title'].fillna('').str.len()
    te = pd.to_datetime(d['tender_end'], errors='coerce', utc=True)
    d['tender_days'] = ((te - d['release_date']).dt.total_seconds() / 86400).fillna(-1).clip(-1, 3650)
    d['month'] = d['release_date'].dt.month.fillna(1).astype(int)
    d['quarter'] = d['release_date'].dt.quarter.fillna(1).astype(int)
    txt = (d['title'].fillna('') + ' ' + d['cpv_desc'].fillna('')).str.lower()
    for kw in KW:
        d['kw_' + kw.replace(' ', '_').replace('-', '_')] = txt.str.contains(kw, regex=False).astype(int)
    d['buyer_id'] = d['buyer_id'].fillna('unknown')
    d['buyer_freq'] = d['buyer_id'].map(hist['buyer_freq']).fillna(1)
    d['buyer_hist_median'] = d['buyer_id'].map(hist['buyer_median']).fillna(hist['global_median'])
    d['cpv_hist_median'] = d['cpv3'].map(hist['cpv_median'])
    d['cpv_hist_median'] = d['cpv_hist_median'].fillna(d['cpv2'].map(hist['cpv2_median'])).fillna(hist['global_median'])
    d['global_median'] = hist['global_median']
    d['buyer_hist_n'] = d['buyer_id'].map(hist['buyer_n']).fillna(0)
    d['buyer_hist_mean'] = d['buyer_id'].map(hist['buyer_mean']).fillna(-1)
    d['buyer_hist_single_rate'] = d['buyer_id'].map(hist['buyer_single_rate']).fillna(-1)
    d['cpv_hist_n'] = d['cpv3'].map(hist['cpv_n']).fillna(0)
    d['cpv_hist_mean'] = d['cpv3'].map(hist['cpv_mean']).fillna(-1)
    d['cpv_hist_single_rate'] = d['cpv3'].map(hist['cpv_single_rate']).fillna(-1)
    return d

FEATURES = None

DROP = ('ocid', 'lot_id', 'title', 'release_date', 'split', 'bid_count', 'year', 'buyer_id',
        'history_mode',
        'tender_days')   # constant in the historical corpus (compiled releases carry no publication
                         # date, so the deadline window cannot be computed), varying at serving time:
                         # a train/serve skew, so it is dropped rather than trusted

def feature_columns(d):
    return [c for c in d.columns if c not in DROP]

CAT = ['cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter']

def matrix(d, features=None):
    cols = features or feature_columns(d)
    X = d[cols].copy()
    for c in CAT:
        X[c] = X[c].astype('category')
    return X
