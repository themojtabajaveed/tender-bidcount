"""Can the missing category code be recovered from the notice text?

CPV is absent from 54% of the later window. If the text predicts the category well enough, the
imputed category becomes a feature and the absent half stops being blind. Measured honestly:
top-1 and top-3 accuracy of the imputer on rows where the true category is known, then the
effect on the forecast for the rows where it is missing.
"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from feature_pipeline import featurize
from features_history import add_history
from baselines import mae_log

lab = pd.read_parquet('labels.parquet')
base = lab[lab.bid_count.notna() & (lab.bid_count >= 1) & (lab.bid_count <= 1000)].copy()
hist = {'global_median': 3.0, 'buyer_freq': {}, 'buyer_median': {}, 'cpv_median': {}, 'cpv2_median': {},
        'buyer_n': {}, 'buyer_mean': {}, 'buyer_single_rate': {}, 'cpv_n': {}, 'cpv_mean': {}, 'cpv_single_rate': {}}
f = featurize(base, hist)
f['release_date'] = pd.to_datetime(f['release_date'], errors='coerce', utc=True)
f = add_history(f, 'buyer_id', 'buyer_hist')
f = add_history(f, 'cpv3', 'cpv_hist')
f['split'] = np.where(f.release_date <= pd.Timestamp('2025-06-30', tz='UTC'), 'train',
                np.where(f.release_date <= pd.Timestamp('2026-03-31', tz='UTC'), 'valid', 'test'))
f['cpv_was_missing'] = f['cpv2'].isna()
text = (f['title'].fillna('') + ' ' + f['cpv_desc'].fillna('')).str.lower()
M = {s: (f.split == s).values for s in ('train', 'valid', 'test')}

# --- imputer: text -> cpv2, trained only where the code exists ---
known = M['train'] & f.cpv2.notna().values
vec = TfidfVectorizer(max_features=20000, min_df=5, ngram_range=(1, 2), sublinear_tf=True)
Xtr = vec.fit_transform(text[known])
clf = SGDClassifier(loss='log_loss', alpha=1e-5, max_iter=30, random_state=7, n_jobs=1)
clf.fit(Xtr, f.cpv2[known].values)
for s in ('valid', 'test'):
    m = M[s] & f.cpv2.notna().values
    if m.sum() == 0: continue
    P = clf.predict_proba(vec.transform(text[m]))
    top1 = (clf.classes_[P.argmax(axis=1)] == f.cpv2[m].values).mean()
    top3 = np.mean([f.cpv2[m].values[i] in clf.classes_[np.argsort(P[i])[-3:]] for i in range(len(P))])
    print('%s imputer top-1 %.3f  top-3 %.3f  (n=%d)' % (s, top1, top3, int(m.sum())))

# --- use the imputed category as a feature ---
Pall = clf.predict_proba(vec.transform(text))
f['cpv2_imputed'] = clf.classes_[Pall.argmax(axis=1)]
f['cpv2_imputed_p'] = Pall.max(axis=1)
f['cpv2_used'] = f.cpv2.fillna(pd.Series(f.cpv2_imputed, index=f.index))
cols = [c for c in json.load(open('models/features.json')) if c in f.columns]
extra = ['cpv2_imputed', 'cpv2_imputed_p']
f['cpv2'] = f['cpv2_used']
y = np.log1p(f.bid_count.values)
fitmask = (f.split.isin(['train', 'valid'])).values

def run(cols_, tag):
    X = f[cols_].copy()
    for c in ('cpv2', 'cpv3', 'cpv5', 'category', 'method', 'month', 'quarter', 'cpv2_imputed'):
        if c in X: X[c] = X[c].astype('category')
    m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=800, learning_rate=0.04,
                          num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(X[fitmask], y[fitmask])
    mu = np.clip(np.expm1(m.predict(X[M['test']])), 1, None)
    yy = f.bid_count.values[M['test']]
    miss = f.cpv2_used.isna().values[M['test']]
    truly_absent = f.cpv_was_missing.values[M['test']]
    print(tag, json.dumps({'all': round(mae_log(yy, mu), 4),
                           'cpv_absent': round(mae_log(yy[truly_absent], mu[truly_absent]), 4),
                           'n_absent': int(truly_absent.sum())}))

run(cols, 'shipped features          ')
run(cols + extra, 'plus imputed cpv2 + prob  ')
