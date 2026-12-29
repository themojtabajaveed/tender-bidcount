"""Write features_frozen.parquet: the same table with history frozen at the cut.

Expanding history features are replaced by the static train-only lookups the shipped forecaster
carries in models/history.pkl, so training, evaluation and serving all see identical semantics.
"""
import json, pickle
import pandas as pd

CUT = pd.Timestamp('2025-06-30', tz='UTC')
df = pd.read_parquet('features_hist.parquet')
hist = pickle.load(open('models/history.pkl', 'rb'))
df['buyer_hist_n'] = df.buyer_id.map(hist['buyer_n']).fillna(0)
df['buyer_hist_mean'] = df.buyer_id.map(hist['buyer_mean']).fillna(-1)
df['buyer_hist_single_rate'] = df.buyer_id.map(hist['buyer_single_rate']).fillna(-1)
df['cpv_hist_n'] = df.cpv3.map(hist['cpv_n']).fillna(0)
df['cpv_hist_mean'] = df.cpv3.map(hist['cpv_mean']).fillna(-1)
df['cpv_hist_single_rate'] = df.cpv3.map(hist['cpv_single_rate']).fillna(-1)
df['buyer_hist_median'] = df.buyer_id.map(hist['buyer_median']).fillna(hist['global_median'])
df['cpv_hist_median'] = df.cpv3.map(hist['cpv_median']).fillna(hist['global_median'])
df['buyer_freq'] = df.buyer_id.map(hist['buyer_freq']).fillna(1)
df['history_mode'] = 'frozen_at_%s' % CUT.date()
df.to_parquet('features_frozen.parquet', index=False)
print('rows', len(df), 'columns', len(df.columns), 'mode', df.history_mode.iloc[0])
