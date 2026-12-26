"""Build the pre-deadline feature table and the temporal split.

Every column is marked in FEATURES.md with the OCDS field path it comes from and why it
existed before the bid deadline. Award fields and anything post-deadline are excluded
from the feature set and kept only for analysis.
"""
import json
import numpy as np
import pandas as pd

OUTLIER_MAX = 1000      # bids above this are data errors (0.009% of rows); dropped, documented
TRAIN_END = '2025-06-30'
VALID_END = '2026-03-31'

def main():
    df = pd.read_parquet('labels.parquet')
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce', utc=True)
    n0 = len(df)
    df = df[df.bid_count.notna()].copy()
    n_lab = len(df)
    df = df[(df.bid_count >= 1) & (df.bid_count <= OUTLIER_MAX)].copy()
    n_out = n_lab - len(df)

    # --- features known at publication -------------------------------------
    cpv = df['cpv'].fillna(df['cpv_lot']).astype('string')
    df['cpv2'] = cpv.str[:2]
    df['cpv3'] = cpv.str[:3]
    df['cpv5'] = cpv.str[:5]
    df['has_cpv'] = cpv.notna()
    df['category'] = df['category'].fillna('unknown')
    df['method'] = df['method'].fillna('unknown')
    df['regime_pa2023'] = (df['legal_basis'] == 'UKPGA:2023/54').astype(int)
    df['value'] = pd.to_numeric(df['lot_value'].fillna(df['value_amount']), errors='coerce')
    df['value_missing'] = df['value'].isna().astype(int)
    df['log_value'] = np.log1p(df['value'].fillna(0))
    df['n_lots'] = pd.to_numeric(df['n_lots'], errors='coerce').fillna(1)
    df['n_items'] = pd.to_numeric(df['n_items'], errors='coerce').fillna(0)
    df['n_docs'] = pd.to_numeric(df['n_docs'], errors='coerce').fillna(0)
    df['desc_len'] = pd.to_numeric(df['desc_len'], errors='coerce').fillna(0)
    df['title_len'] = df['title'].fillna('').str.len()
    te = pd.to_datetime(df['tender_end'], errors='coerce', utc=True)
    df['tender_days'] = (te - df['release_date']).dt.total_seconds() / 86400
    df['tender_days'] = df['tender_days'].fillna(-1).clip(-1, 3650)
    df['month'] = df['release_date'].dt.month.fillna(1).astype(int)
    df['quarter'] = df['release_date'].dt.quarter.fillna(1).astype(int)
    txt = (df['title'].fillna('') + ' ' + df['cpv_desc'].fillna('')).str.lower()
    for kw in ['framework', 'dps', 'dynamic purchasing', 'call-off', 'call off', 'below threshold',
               'without competition', 'single source', 'direct award']:
        df['kw_' + kw.replace(' ', '_').replace('-', '_')] = txt.str.contains(kw, regex=False).astype(int)
    df['buyer_id'] = df['buyer_id'].fillna('unknown')
    df['buyer_freq'] = df.groupby('buyer_id')['buyer_id'].transform('size')

    # --- split (temporal, before any target encoding) ----------------------
    d = df['release_date']
    df['split'] = np.where(d <= pd.Timestamp(TRAIN_END, tz='UTC'), 'train',
                    np.where(d <= pd.Timestamp(VALID_END, tz='UTC'), 'valid', 'test'))
    tr = df[df.split == 'train']
    # history encodings computed on TRAIN ONLY, so no test-period information leaks in
    g_med = np.expm1(np.log1p(tr.bid_count).median())
    buyer_med = tr.groupby('buyer_id').bid_count.median()
    cpv_med = tr.groupby('cpv3').bid_count.median()
    cpv2_med = tr.groupby('cpv2').bid_count.median()
    df['buyer_hist_median'] = df.buyer_id.map(buyer_med)
    df['cpv_hist_median'] = df.cpv3.map(cpv_med).fillna(df.cpv2.map(cpv2_med))
    df['global_median'] = g_med
    df['buyer_hist_median'] = df.buyer_hist_median.fillna(g_med)
    df['cpv_hist_median'] = df.cpv_hist_median.fillna(g_med)

    keep = ['ocid', 'lot_id', 'title', 'release_date', 'split', 'bid_count', 'year', 'cpv2', 'cpv3', 'cpv5', 'has_cpv',
            'category', 'method', 'regime_pa2023', 'value', 'value_missing', 'log_value',
            'n_lots', 'n_items', 'n_docs', 'desc_len', 'title_len', 'tender_days', 'month',
            'quarter', 'buyer_id', 'buyer_freq', 'buyer_hist_median', 'cpv_hist_median',
            'global_median'] + [c for c in df.columns if c.startswith('kw_')]
    out = df[keep].copy()
    out.to_parquet('features.parquet', index=False)
    print(json.dumps({
        'rows_in': n0, 'rows_labelled': n_lab, 'rows_dropped_outlier': n_out, 'rows_out': len(out),
        'split': out.split.value_counts().to_dict(),
        'split_dates': {s: [str(g.release_date.min().date()), str(g.release_date.max().date())]
                        for s, g in out.groupby('split')},
        'features': len(keep) - 5,
        'test_rows_after_train_cut': int((out[out.split == 'test'].release_date <=
                                          out[out.split == 'train'].release_date.max()).sum()),
    }, indent=1))

if __name__ == '__main__':
    main()
