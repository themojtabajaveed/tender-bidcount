"""Decision-relevant metrics and slice report on the later window."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import brier_score_loss
from baselines import mae_log

df = pd.read_parquet('features.parquet')
cat = ['cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter']
feats = [c for c in df.columns if c not in ('ocid', 'release_date', 'split', 'bid_count', 'year', 'buyer_id')]
X = df[feats].copy()
for c in cat: X[c] = X[c].astype('category')
M = {s: (df.split == s).values for s in ('train', 'valid', 'test')}
ylog = np.log1p(df.bid_count.values)

med = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=3000, learning_rate=0.04,
                        num_leaves=63, min_child_samples=40, random_state=7, n_jobs=1, verbose=-1)
med.fit(X[M['train']], ylog[M['train']], eval_set=[(X[M['valid']], ylog[M['valid']])],
        eval_metric='quantile', callbacks=[lgb.early_stopping(150, verbose=False)])
clf = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                         random_state=7, n_jobs=1, verbose=-1)
clf.fit(X[M['train']], (df.bid_count.values[M['train']] == 1).astype(int),
        eval_set=[(X[M['valid']], (df.bid_count.values[M['valid']] == 1).astype(int))],
        callbacks=[lgb.early_stopping(100, verbose=False)])

te = df[M['test']].copy()
te['pred_median'] = np.clip(np.expm1(med.predict(X[M['test']])), 1, None)
te['p_single'] = clf.predict_proba(X[M['test']])[:, 1]

print('== top-decile precision (lowest predicted field)')
for k in (0.10, 0.20):
    thr = te.pred_median.quantile(k)
    sel = te[te.pred_median <= thr]
    print('  bottom %.0f%% (n=%d): actual <=2 bids in %.1f%%, exactly 1 bid in %.1f%%, mean actual %.2f'
          % (k*100, len(sel), 100*(sel.bid_count <= 2).mean(), 100*(sel.bid_count == 1).mean(), sel.bid_count.mean()))
print('  base rate on test: <=2 bids %.1f%%, exactly 1 %.1f%%'
      % (100*(te.bid_count <= 2).mean(), 100*(te.bid_count == 1).mean()))

print('\n== reliability of P(single bid) (test)')
te['bin'] = pd.qcut(te.p_single, 10, duplicates='drop')
rel = te.groupby('bin', observed=True).agg(n=('p_single', 'size'), pred=('p_single', 'mean'),
                                           actual=('bid_count', lambda s: (s == 1).mean()))
rel['pred'] = rel.pred.round(3); rel['actual'] = rel.actual.round(3)
print(rel.to_string())
print('Brier %.4f' % brier_score_loss((te.bid_count == 1).astype(int), te.p_single))

print('\n== slices (test), MAE of log-bids')
te['err'] = np.abs(np.log1p(te.bid_count) - np.log1p(te.pred_median))
for col, name in [('method', 'procedure'), ('regime_pa2023', 'regime'), ('category', 'category')]:
    g = te.groupby(col).agg(n=('err', 'size'), mae=('err', 'mean'), actual_med=('bid_count', 'median'))
    print('--', name); print(g.sort_values('n', ascending=False).head(6).round(3).to_string())
te['cpv2n'] = te.cpv2.fillna('??')
g = te.groupby('cpv2n').agg(n=('err', 'size'), mae=('err', 'mean'), actual_med=('bid_count', 'median'))
print('-- worst CPV2 by MAE (n>=300)'); print(g[g.n >= 300].sort_values('mae', ascending=False).head(8).round(3).to_string())
te['value_band'] = pd.cut(te.value.fillna(-1), [-2, 0, 1e4, 1e5, 1e6, 1e7, 1e9],
                          labels=['missing', '<10k', '10k-100k', '100k-1m', '1m-10m', '>10m'])
g = te.groupby('value_band', observed=True).agg(n=('err', 'size'), mae=('err', 'mean'), actual_med=('bid_count', 'median'))
print('-- value band'); print(g.round(3).to_string())
