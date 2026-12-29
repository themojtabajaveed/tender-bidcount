"""Prediction intervals: quantile 0.1 and 0.9 models around the median, plus a saved reliability curve."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import brier_score_loss
from feature_pipeline import matrix, feature_columns
from baselines import mae_log

df = pd.read_parquet('features_frozen.parquet')
feats = json.load(open('models/features.json'))
X = matrix(df, feats)
ylog = np.log1p(df.bid_count.values)
M = {s: (df.split == s).values for s in ('train', 'valid', 'test')}
fit = (df.split != 'test').values

models = {}
for q in (0.1, 0.5, 0.9):
    m = lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=600, learning_rate=0.04,
                          num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(X[fit], ylog[fit])
    models[q] = m
    m.booster_.save_model('models/q%d.txt' % int(q * 100))

y = df.bid_count.values
lo = np.clip(np.expm1(models[0.1].predict(X)), 1, None)
med = np.clip(np.expm1(models[0.5].predict(X)), 1, None)
hi = np.clip(np.expm1(models[0.9].predict(X)), 1, None)
hi = np.maximum(hi, med)

for s in ('valid', 'test'):
    m = M[s]
    inside = ((y[m] >= lo[m]) & (y[m] <= hi[m])).mean()
    print('%s  coverage of the 10-90 interval %.3f  median mae_log %.4f  width median %.1f'
          % (s, inside, mae_log(y[m], med[m]), np.median(hi[m] - lo[m])))

# reliability curve saved as an artefact
clf = lgb.Booster(model_file='models/p_single.txt')
p = clf.predict(X[M['test']])
d = pd.DataFrame({'p': p, 'actual': (y[M['test']] == 1).astype(int)})
d['bin'] = pd.qcut(d.p, 10, duplicates='drop')
rel = d.groupby('bin', observed=True).agg(n=('p', 'size'), predicted=('p', 'mean'), actual=('actual', 'mean'))
rel['abs_gap'] = (rel.predicted - rel.actual).abs()
rel.round(4).to_csv('reliability_test.csv')
print('\nreliability (test), max gap %.3f, mean gap %.3f, Brier %.4f'
      % (rel.abs_gap.max(), rel.abs_gap.mean(), brier_score_loss(d.actual, d.p)))
print(rel.round(3).to_string())
