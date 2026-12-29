"""Slice report with the shipped median model, on the later window only."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from feature_pipeline import matrix
from baselines import mae_log

df = pd.read_parquet('features_frozen.parquet')
feats = json.load(open('models/features.json'))
X = matrix(df, feats)
m = lgb.Booster(model_file='models/q50.txt')
te = df[df.split == 'test'].copy()
te['pred'] = np.clip(np.expm1(m.predict(X[(df.split == 'test').values])), 1, None)
te['err'] = np.abs(np.log1p(te.bid_count) - np.log1p(te.pred))
te['cpv_absent'] = te.cpv2.isna()
te['value_band'] = pd.cut(te.value.fillna(-1), [-2, 0, 1e4, 1e5, 1e6, 1e7, 1e9],
                          labels=['missing', '<10k', '10k-100k', '100k-1m', '1m-10m', '>10m'])
te['tender_len'] = pd.cut(te.tender_days, [-2, 0, 21, 35, 60, 4000],
                          labels=['none', '<3w', '3-5w', '5-9w', '>9w'])
lines = ['# Where the model fails', '',
         'Shipped median model, later window only (%d lots). MAE is on log1p(bids).' % len(te), '',
         'Read this with one correction: the split that matters is procedure type, not CPV',
         'availability. Open procedures score about 0.55 whether or not the category code is',
         'present; limited and direct awards score 0.16 to 0.22. A text imputer recovers the',
         'missing category with 97% top-1 accuracy and changes the forecast by 0.002, so the',
         'code was never the constraint. RESULTS.md has the experiment.', '',
         'Where this should not be used: any open competition where the bid is expensive to',
         'prepare and the interval is wide. The 10-90 interval is 8.7 bids wide at the median,',
         'which is honest but not decision-grade for a single lot; the model is decision-grade',
         'only for the low-competition flag, where 95.2 percent of flagged lots drew two bids',
         'or fewer against a 40.3 percent base rate.', '']
def block(title, col, minn=200):
    g = te.groupby(col, observed=True).agg(n=('err', 'size'), mae=('err', 'mean'),
                                           actual_median=('bid_count', 'median'),
                                           predicted_median=('pred', 'median'))
    g = g[g.n >= minn].sort_values('mae', ascending=False)
    lines.append('## ' + title); lines.append('')
    lines.append(g.round(3).to_markdown())
    lines.append('')
block('CPV availability', 'cpv_absent', 1)
block('Procedure', 'method')
block('Regime', 'regime_pa2023', 1)
block('Category', 'category')
block('Value band', 'value_band', 100)
block('Deadline window', 'tender_len', 100)
te['cpv2s'] = te.cpv2.fillna('??')
block('CPV division (worst first, n>=300)', 'cpv2s', 300)
open('SLICES.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines[:40]))
