"""Forecast the size of the field for one procurement.

    python3 forecast.py --ocid ocds-h6vhtk-04e7a5
    python3 forecast.py --release-file some_release.json

Returns the median expected bids, a 10-90 interval, and P(single bid).
"""
import argparse, json, pickle, urllib.request
import numpy as np, pandas as pd, lightgbm as lgb
from tender_features import rows_from_release
from feature_pipeline import featurize, matrix

BASE = 'https://www.find-tender.service.gov.uk/api/1.0/ocdsReleasePackages'

def fetch_ocid(ocid):
    url = '%s/%s' % (BASE, ocid)
    req = urllib.request.Request(url, headers={'User-Agent': 'tender-bidcount-cli/0.1'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read()).get('releases') or []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ocid'); ap.add_argument('--release-file')
    a = ap.parse_args()
    if a.release_file:
        rels = [json.load(open(a.release_file))]
    elif a.ocid:
        rels = fetch_ocid(a.ocid)
    else:
        ap.error('give --ocid or --release-file')
    if not rels:
        print(json.dumps({'error': 'no release found'})); return
    rel = sorted(rels, key=lambda r: r.get('date', ''))[-1]
    rows = rows_from_release(rel, keep_all=True)
    if not rows:
        print(json.dumps({'error': 'no lots in release'})); return
    hist = pickle.load(open('models/history.pkl', 'rb'))
    feats = json.load(open('models/features.json'))
    d = featurize(pd.DataFrame(rows), hist)
    X = matrix(d, feats)
    out = []
    for q, tag in ((0.1, 'low'), (0.5, 'median'), (0.9, 'high')):
        m = lgb.Booster(model_file='models/q%d.txt' % int(q * 100))
        d['pred_' + tag] = np.clip(np.expm1(m.predict(X)), 1, None)
    clf = lgb.Booster(model_file='models/p_single.txt')
    d['p_single'] = clf.predict(X)
    for rec in d[['ocid', 'lot_id', 'title', 'buyer_name', 'pred_low', 'pred_median', 'pred_high', 'p_single']].to_dict('records'):
        rec = {k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v) for k, v in rec.items()}
        out.append(rec)
    print(json.dumps({'notice': rel.get('ocid'), 'date': rel.get('date'), 'lots': out}, indent=1))

if __name__ == '__main__':
    main()
