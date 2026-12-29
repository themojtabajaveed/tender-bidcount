"""Score live tenders at publication and write a timestamped, immutable forecast record.

Run: python3 forward_log.py [--limit 100]
Writes forecasts/forecast-<utc timestamp>.jsonl, one row per lot, plus a .sha256 sidecar.
A later run of grade_log.py fills in the actual bid count once the award is published.
"""
import argparse, hashlib, json, os, pickle, time, urllib.request
import numpy as np, pandas as pd, lightgbm as lgb
from tender_features import rows_from_release
from feature_pipeline import featurize, matrix

BASE = 'https://www.find-tender.service.gov.uk/api/1.0/ocdsReleasePackages'

def fetch(limit):
    url = '%s?stages=tender&limit=%d' % (BASE, limit)
    req = urllib.request.Request(url, headers={'User-Agent': 'tender-bidcount-forward-log/0.1'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=100)
    a = ap.parse_args()
    pkg = fetch(a.limit)
    rows = []
    for rel in pkg.get('releases', []):
        rows += rows_from_release(rel, keep_all=True)
    if not rows:
        print('no tender releases returned'); return
    raw = pd.DataFrame(rows)
    hist = pickle.load(open('models/history.pkl', 'rb'))
    d = featurize(raw, hist)
    feats = json.load(open('models/features.json'))
    X = matrix(d, feats)
    model_path = 'models/q50.txt'          # the same median model forecast.py serves
    model_sha = hashlib.sha256(open(model_path, 'rb').read()).hexdigest()
    med = lgb.Booster(model_file=model_path)
    clf = lgb.Booster(model_file='models/p_single.txt')
    d['pred_median_bids'] = np.clip(np.expm1(med.predict(X)), 1, None).round(2)
    d['p_single_bid'] = clf.predict(X).round(4)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    os.makedirs('forecasts', exist_ok=True)
    path = 'forecasts/forecast-%s.jsonl' % stamp.replace(':', '')
    cols = ['ocid', 'lot_id', 'title', 'buyer_name', 'cpv3', 'method', 'value',
            'tender_end', 'pred_median_bids', 'p_single_bid']
    with open(path, 'w') as f:
        for rec in d[cols].to_dict('records'):
            rec = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in rec.items()}
            rec['forecast_at'] = stamp
            rec['model'] = 'quantile-0.5'
            rec['model_sha256'] = model_sha
            rec['history_mode'] = 'frozen_at_2025-06-30'
            rec['schema'] = 2
            f.write(json.dumps(rec, default=str) + '\n')
    h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    open(path + '.sha256', 'w').write(h + '\n')
    print(json.dumps({'forecast_at': stamp, 'lots': len(d), 'file': path, 'sha256': h,
                      'median_pred': float(d.pred_median_bids.median()),
                      'share_p_single_gt_0.5': round(float((d.p_single_bid > 0.5).mean()), 3)}))
    print(d[['title', 'pred_median_bids', 'p_single_bid']].head(5).to_string())

if __name__ == '__main__':
    main()
