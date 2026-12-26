"""M3/M4: baselines and a first count model, scored on the later window only."""
import json
import numpy as np
import pandas as pd

def poisson_dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    return float(2 * np.mean(y * np.log(np.clip(y, 1e-9, None) / mu) - (y - mu)))

def mae_log(y, mu):
    return float(np.mean(np.abs(np.log1p(y) - np.log1p(np.clip(mu, 1e-6, None)))))

def report(name, y, mu):
    return {'model': name, 'mae_log': round(mae_log(y, mu), 4),
            'poisson_dev': round(poisson_dev(y, mu), 4),
            'mean_pred': round(float(np.mean(mu)), 2)}

def main():
    df = pd.read_parquet('features.parquet')
    tr = df[df.split == 'train']; va = df[df.split == 'valid']; te = df[df.split == 'test']
    rows = []
    for split_name, d in [('valid', va), ('test', te)]:
        y = d.bid_count.values
        rows.append(dict(split=split_name, **report('global_median', y, d.global_median.values)))
        rows.append(dict(split=split_name, **report('buyer_history_median', y, d.buyer_hist_median.values)))
        rows.append(dict(split=split_name, **report('cpv_history_median', y, d.cpv_hist_median.values)))
        # keyword heuristic: no-competition wording implies a very small field
        kw = d[['kw_without_competition', 'kw_direct_award', 'kw_single_source']].max(axis=1).values
        heur = np.where(kw == 1, 1.5, d.cpv_hist_median.values)
        rows.append(dict(split=split_name, **report('keyword_heuristic', y, heur)))
    base = pd.DataFrame(rows)
    print(base.pivot(index='model', columns='split', values='mae_log').round(4).to_string())
    print()
    print(base.pivot(index='model', columns='split', values='poisson_dev').round(3).to_string())

    import lightgbm as lgb
    cat = ['cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter']
    feats = [c for c in df.columns if c not in ('ocid', 'release_date', 'split', 'bid_count', 'year', 'buyer_id')]
    X = df[feats].copy()
    for c in cat:
        X[c] = X[c].astype('category')
    m = lgb.LGBMRegressor(objective='poisson', n_estimators=2000, learning_rate=0.05,
                          num_leaves=63, min_child_samples=50, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(X[(df.split == 'train').values], tr.bid_count,
          eval_set=[(X[(df.split == 'valid').values], va.bid_count)], eval_metric='poisson',
          callbacks=[lgb.early_stopping(100, verbose=False)])
    res = []
    for split_name, d in [('valid', va), ('test', te)]:
        mu = m.predict(X[(df.split == split_name).values])
        res.append(dict(split=split_name, **report('lightgbm_poisson', d.bid_count.values, mu)))
    print()
    print(pd.DataFrame(res).to_string(index=False))
    print('best_iteration', m.best_iteration_)
    # calibration for P(single bid)
    c = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.05, num_leaves=63,
                           min_child_samples=50, random_state=7, n_jobs=1, verbose=-1)
    c.fit(X[(df.split == 'train').values], (tr.bid_count == 1).astype(int),
          eval_set=[(X[(df.split == 'valid').values], (va.bid_count == 1).astype(int))],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    from sklearn.metrics import brier_score_loss
    for split_name, d in [('valid', va), ('test', te)]:
        p = c.predict_proba(X[(df.split == split_name).values])[:, 1]
        y1 = (d.bid_count == 1).astype(int).values
        base_rate = float((tr.bid_count == 1).mean())
        print(split_name, 'Brier model %.4f  Brier base-rate %.4f  base rate %.3f  mean pred %.3f'
              % (brier_score_loss(y1, p), brier_score_loss(y1, np.full_like(p, base_rate)), base_rate, p.mean()))
    imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False).head(12)
    print('\ntop features\n', imp.to_string())

if __name__ == '__main__':
    main()
