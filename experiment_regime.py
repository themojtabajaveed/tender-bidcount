"""Does training inside the post-Procurement-Act regime fix the CPV-absent half?

CPV is absent from 54% of later-window notices but from only 0.3% of the training rows, so the
model has almost never seen the regime it is being asked to predict. This trains a model on the
regime only (notices from 24 Feb 2025) and compares it with the shipped model on the same rows.
"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from feature_pipeline import featurize, matrix, feature_columns
from features_history import add_history
from baselines import mae_log

REGIME_START = pd.Timestamp('2025-02-24', tz='UTC')
TRAIN_END = pd.Timestamp('2026-01-31', tz='UTC')
VALID_END = pd.Timestamp('2026-03-31', tz='UTC')

lab = pd.read_parquet('labels.parquet')
hist = {}
d = featurize(lab[lab.bid_count.notna()].copy(), {k: v for k, v in []}) if False else None
# build history lookups from the whole labelled corpus (expanding features below are strictly past)
hist = {'global_median': 3.0, 'buyer_freq': {}, 'buyer_median': {}, 'cpv_median': {}, 'cpv2_median': {},
        'buyer_n': {}, 'buyer_mean': {}, 'buyer_single_rate': {}, 'cpv_n': {}, 'cpv_mean': {}, 'cpv_single_rate': {}}
base = lab[lab.bid_count.notna() & (lab.bid_count >= 1) & (lab.bid_count <= 1000)].copy()
feat = featurize(base, hist)
feat['release_date'] = pd.to_datetime(feat['release_date'], errors='coerce', utc=True)
feat = add_history(feat, 'buyer_id', 'buyer_hist')
feat = add_history(feat, 'cpv3', 'cpv_hist')
feat['split'] = np.where(feat.release_date < REGIME_START, 'pre',
                  np.where(feat.release_date <= TRAIN_END, 'train',
                    np.where(feat.release_date <= VALID_END, 'valid', 'test')))
cols = [c for c in json.load(open('models/features.json')) if c in feat.columns]
print('features', len(cols))
X = matrix(feat, cols)
y = np.log1p(feat.bid_count.values)
M = {s: (feat.split == s).values for s in ('pre', 'train', 'valid', 'test')}
print('rows', {k: int(v.sum()) for k, v in M.items()})

def fit_eval(mask_train, tag):
    m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=800, learning_rate=0.04,
                          num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(X[mask_train], y[mask_train])
    out = {}
    for s in ('valid', 'test'):
        mu = np.clip(np.expm1(m.predict(X[M[s]])), 1, None)
        yy = feat.bid_count.values[M[s]]
        miss = feat.cpv2.isna().values[M[s]]
        out[s] = {'all': round(mae_log(yy, mu), 4),
                  'cpv_present': round(mae_log(yy[~miss], mu[~miss]), 4),
                  'cpv_absent': round(mae_log(yy[miss], mu[miss]), 4),
                  'n_absent': int(miss.sum())}
    print(tag, json.dumps(out))
    return m

# arm A: shipped design (train on everything before the test window)
fit_eval((feat.split.isin(['pre', 'train', 'valid'])).values, 'A all-history    ')
# arm B: regime only
fit_eval(M['train'], 'B regime-only    ')
# arm C: regime only, restricted to CPV-absent rows at fit time is not possible (too few); skip
