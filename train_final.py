"""Fit the shipped models on all labelled data up to the cut, save them, and save the history lookups."""
import json, numpy as np, pandas as pd, lightgbm as lgb, pickle
from feature_pipeline import matrix, feature_columns

df = pd.read_parquet('features_frozen.parquet')
tr = df[df.split != 'test']
X = matrix(df)
ylog = np.log1p(df.bid_count.values)
mask = (df.split != 'test').values

med = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=556, learning_rate=0.04,
                        num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                        random_state=7, n_jobs=1, verbose=-1)
med.fit(X[mask], ylog[mask])
clf = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                         random_state=7, n_jobs=1, verbose=-1)
clf.fit(X[mask], (df.bid_count.values[mask] == 1).astype(int))
med.booster_.save_model('models/median.txt'); clf.booster_.save_model('models/p_single.txt')

hist = {
    'global_median': float(np.expm1(np.log1p(df[df.split == 'train'].bid_count).median())),
    'buyer_freq': df[df.split == 'train'].groupby('buyer_id').size().to_dict(),
    'buyer_median': df[df.split == 'train'].groupby('buyer_id').bid_count.median().to_dict(),
    'cpv_median': df[df.split == 'train'].groupby('cpv3').bid_count.median().to_dict(),
    'cpv2_median': df[df.split == 'train'].groupby('cpv2').bid_count.median().to_dict(),
    'buyer_n': df[df.split == 'train'].groupby('buyer_id').size().to_dict(),
    'buyer_mean': df[df.split == 'train'].groupby('buyer_id').bid_count.mean().to_dict(),
    'buyer_single_rate': df[df.split == 'train'].groupby('buyer_id').bid_count.apply(lambda s: (s == 1).mean()).to_dict(),
    'cpv_n': df[df.split == 'train'].groupby('cpv3').size().to_dict(),
    'cpv_mean': df[df.split == 'train'].groupby('cpv3').bid_count.mean().to_dict(),
    'cpv_single_rate': df[df.split == 'train'].groupby('cpv3').bid_count.apply(lambda s: (s == 1).mean()).to_dict(),
}
import os
os.makedirs('models', exist_ok=True)
pickle.dump(hist, open('models/history.pkl', 'wb'))
json.dump(feature_columns(df), open('models/features.json', 'w'))
print('models saved; train rows', int(mask.sum()), 'global median', round(hist['global_median'], 2))
