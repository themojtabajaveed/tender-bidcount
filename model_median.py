"""M4b: median-oriented objective, scored against the same baselines."""
import numpy as np, pandas as pd, lightgbm as lgb
from baselines import poisson_dev, mae_log

df = pd.read_parquet('features.parquet')
cat = ['cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter']
feats = [c for c in df.columns if c not in ('ocid', 'release_date', 'split', 'bid_count', 'year', 'buyer_id')]
X = df[feats].copy()
for c in cat: X[c] = X[c].astype('category')
mask = {s: (df.split == s).values for s in ('train', 'valid', 'test')}
y = np.log1p(df.bid_count.values)
m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=3000, learning_rate=0.04,
                      num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                      random_state=7, n_jobs=1, verbose=-1)
m.fit(X[mask['train']], y[mask['train']],
      eval_set=[(X[mask['valid']], y[mask['valid']])], eval_metric='quantile',
      callbacks=[lgb.early_stopping(150, verbose=False)])
for s in ('valid', 'test'):
    mu = np.clip(np.expm1(m.predict(X[mask[s]])), 1, None)
    yy = df.bid_count.values[mask[s]]
    print('%s  mae_log %.4f  poisson_dev %.3f  mean_pred %.2f  median_pred %.2f'
          % (s, mae_log(yy, mu), poisson_dev(yy, mu), mu.mean(), np.median(mu)))
print('best_iteration', m.best_iteration_)
