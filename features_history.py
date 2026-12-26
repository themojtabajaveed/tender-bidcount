"""Expanding, strictly-past history features (buyer and CPV3), then re-score the median model.

A row's history features use only rows with an earlier release date, so no future
information enters, in training or in test.
"""
import numpy as np, pandas as pd, lightgbm as lgb
from baselines import mae_log, poisson_dev

def add_history(df, key, prefix):
    d = df.sort_values(['release_date', 'ocid', 'lot_id']).copy()
    g = d.groupby(key, observed=True, sort=False)
    d[prefix + '_n'] = g.cumcount().astype('float32')
    d[prefix + '_sum'] = g['bid_count'].cumsum().astype('float32') - d['bid_count']
    d['_single'] = (d['bid_count'] == 1).astype('int32')
    d[prefix + '_single'] = (d.groupby(key, observed=True, sort=False)['_single'].cumsum() - d['_single']).astype('float32')
    n = d[prefix + '_n'].replace(0, np.nan)
    d[prefix + '_mean'] = (d[prefix + '_sum'] / n).fillna(-1).astype('float32')
    d[prefix + '_single_rate'] = (d[prefix + '_single'] / n).fillna(-1).astype('float32')
    return d.drop(columns=[prefix + '_sum', prefix + '_single', '_single']).sort_index()

def main():
    df = pd.read_parquet('features.parquet')
    df = add_history(df, 'buyer_id', 'buyer_hist')
    df = add_history(df, 'cpv3', 'cpv_hist')
    df.to_parquet('features_hist.parquet', index=False)
    M = {s: (df.split == s).values for s in ('train', 'valid', 'test')}
    cat = ['cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter']
    feats = [c for c in df.columns if c not in ('ocid', 'lot_id', 'title', 'release_date', 'split',
                                                'bid_count', 'year', 'buyer_id')]
    X = df[feats].copy()
    for c in cat: X[c] = X[c].astype('category')
    ylog = np.log1p(df.bid_count.values)
    m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=3000, learning_rate=0.04,
                          num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(X[M['train']], ylog[M['train']], eval_set=[(X[M['valid']], ylog[M['valid']])],
          eval_metric='quantile', callbacks=[lgb.early_stopping(150, verbose=False)])
    for s in ('valid', 'test'):
        mu = np.clip(np.expm1(m.predict(X[M[s]])), 1, None)
        y = df.bid_count.values[M[s]]
        miss = df.cpv2.isna().values[M[s]]
        print('%s mae_log %.4f dev %.3f | cpv absent %.4f (n=%d) cpv present %.4f'
              % (s, mae_log(y, mu), poisson_dev(y, mu), mae_log(y[miss], mu[miss]), miss.sum(),
                 mae_log(y[~miss], mu[~miss])))
    print('iters', m.best_iteration_)
    print(pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False).head(8).to_string())

if __name__ == '__main__':
    main()
