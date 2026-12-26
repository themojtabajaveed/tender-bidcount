"""Does text recover what missing CPV loses? Median model with TF-IDF on title+description.

CPV is absent from 54% of the later-window rows (a data-quality change in Find a Tender
releases after the Procurement Act), so a model leaning on cpv5 cannot be shipped as is.
"""
import numpy as np, pandas as pd, lightgbm as lgb, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from baselines import mae_log, poisson_dev

df = pd.read_parquet('features.parquet')
lab = pd.read_parquet('labels.parquet')[['ocid', 'lot_id', 'cpv_desc']].drop_duplicates(['ocid', 'lot_id'])
df = df.merge(lab, on=['ocid', 'lot_id'], how='left')
text = (df['title'].fillna('') + ' ' + df['cpv_desc'].fillna('')).str.lower()
M = {s: (df.split == s).values for s in ('train', 'valid', 'test')}
vec = TfidfVectorizer(max_features=600, min_df=20, ngram_range=(1, 2), sublinear_tf=True)
vec.fit(text[M['train']])
Xall = vec.transform(text)

num = [c for c in df.columns if c not in ('ocid', 'release_date', 'split', 'bid_count', 'year',
                                          'buyer_id', 'title', 'lot_id', 'cpv_desc', 'cpv2', 'cpv3', 'cpv5', 'category')]
N = df[num].apply(pd.to_numeric, errors='coerce').astype('float32')
N['category'] = df['category'].astype('category').cat.codes.astype('float32')
ylog = np.log1p(df.bid_count.values)

def run(cols_numeric, sparse, tag):
    A = sp.hstack([sp.csr_matrix(N[cols_numeric].fillna(-1).values.astype('float32')), sparse]).tocsr()
    m = lgb.LGBMRegressor(objective='quantile', alpha=0.5, n_estimators=3000, learning_rate=0.04,
                          num_leaves=63, min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                          random_state=7, n_jobs=1, verbose=-1)
    m.fit(A[M['train']], ylog[M['train']], eval_set=[(A[M['valid']], ylog[M['valid']])],
          eval_metric='quantile', callbacks=[lgb.early_stopping(150, verbose=False)])
    out = {}
    for s in ('valid', 'test'):
        mu = np.clip(np.expm1(m.predict(A[M[s]])), 1, None)
        y = df.bid_count.values[M[s]]
        out[s] = (round(mae_log(y, mu), 4), round(poisson_dev(y, mu), 3))
        if s == 'test':
            miss = df.cpv2.isna().values[M[s]]
            out['test_cpv_missing'] = (int(miss.sum()), round(mae_log(y[miss], mu[miss]), 4),
                                       round(mae_log(y[~miss], mu[~miss]), 4))
    print(tag, out, 'iters', m.best_iteration_)

run(num, sp.csr_matrix((len(N), 0), dtype='float32'), 'numeric only')
run(num, Xall, 'numeric + tfidf')
