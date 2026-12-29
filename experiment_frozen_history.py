"""Measure the later window the way the shipped forecaster actually runs: history frozen at the cut.

The evaluation in RESULTS.md used expanding history features (a row sees every earlier row, which
is what a live run has). The shipped forecaster instead carries a static history table built on
the training period. Two numbers come out of this file:

  A1  the shipped model, evaluated with frozen history (mismatched feature semantics)
  A2  a model trained AND served with frozen history (consistent, and what production does)

Both are reported. If they are worse than 0.4520, the worse number is the honest production one.
"""
import json, numpy as np, pandas as pd, lightgbm as lgb, pickle
from baselines import mae_log, poisson_dev

CUT = pd.Timestamp('2025-06-30', tz='UTC')

df = pd.read_parquet('features_hist.parquet')
hist = pickle.load(open('models/history.pkl', 'rb'))
feats = json.load(open('models/features.json'))

# freeze: replace the expanding columns with the static train-only lookups the forecaster ships
df['buyer_hist_n'] = df.buyer_id.map(hist['buyer_n']).fillna(0)
df['buyer_hist_mean'] = df.buyer_id.map(hist['buyer_mean']).fillna(-1)
df['buyer_hist_single_rate'] = df.buyer_id.map(hist['buyer_single_rate']).fillna(-1)
df['cpv_hist_n'] = df.cpv3.map(hist['cpv_n']).fillna(0)
df['cpv_hist_mean'] = df.cpv3.map(hist['cpv_mean']).fillna(-1)
df['cpv_hist_single_rate'] = df.cpv3.map(hist['cpv_single_rate']).fillna(-1)
df['buyer_hist_median'] = df.buyer_id.map(hist['buyer_median']).fillna(hist['global_median'])
df['cpv_hist_median'] = df.cpv3.map(hist['cpv_median']).fillna(hist['global_median'])
df['buyer_freq'] = df.buyer_id.map(hist['buyer_freq']).fillna(1)

X = df[feats].copy()
for c in ('cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter'):
    X[c] = X[c].astype('category')
y = np.log1p(df.bid_count.values)
M = {s: (df.split == s).values for s in ('train', 'valid', 'test')}

def score(mu, mask, tag):
    yy = df.bid_count.values[mask]
    print('%-34s mae_log %.4f  poisson_dev %.3f  mean_pred %.2f'
          % (tag, mae_log(yy, mu), poisson_dev(yy, mu), float(np.mean(mu))))

# A1: shipped model, frozen features
shipped = lgb.Booster(model_file='models/q50.txt')
score(np.clip(np.expm1(shipped.predict(X[M['test']])), 1, None), M['test'], 'A1 shipped model, frozen hist')
score(np.clip(np.expm1(shipped.predict(X[M['valid']])), 1, None), M['valid'], 'A1 shipped model, frozen hist (valid)')

# A2: retrained with the same frozen semantics
m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=800, learning_rate=0.04,
                      num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                      random_state=7, n_jobs=1, verbose=-1)
m.fit(X[M['train'] | M['valid']], y[M['train'] | M['valid']])
mu_test = np.clip(np.expm1(m.predict(X[M['test']])), 1, None)
score(mu_test, M['test'], 'A2 frozen-trained, frozen hist')

# the decision metric on the frozen model, same definition as the README
te = df[M['test']].copy()
te['pred'] = mu_test
base = (te.bid_count <= 2).mean()
thr = te.pred.quantile(0.10)
sel = te[te.pred <= thr]
print('A2 decision: base <=2 bids %.3f, flagged decile %.3f (n=%d)'
      % (base, (sel.bid_count <= 2).mean(), len(sel)))

json.dump({'A1_test_mae_log': round(mae_log(df.bid_count.values[M['test']],
                                            np.clip(np.expm1(shipped.predict(X[M['test']])), 1, None)), 4),
           'A2_test_mae_log': round(mae_log(df.bid_count.values[M['test']], mu_test), 4),
           'A2_decision_flagged_decile': round(float((sel.bid_count <= 2).mean()), 3),
           'A2_decision_base_rate': round(float(base), 3)},
          open('frozen_history_result.json', 'w'), indent=1)
