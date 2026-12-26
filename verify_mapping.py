"""Check tender_features.rows_from_release reproduces labels.parquet for archived releases."""
import gzip, json, os, random
import pandas as pd
from tender_features import rows_from_release

lab = pd.read_parquet('labels.parquet')
have = set(lab.ocid)
random.seed(3)
picked = []
with gzip.open(os.path.join(os.environ.get('BULK_DIR', '/tmp/tender-bulk'), '2026.jsonl.gz'), 'rt') as f:
    for line in f:
        r = json.loads(line)
        if r.get('ocid') in have and random.random() < 0.01:
            picked.append(r)
        if len(picked) >= 40:
            break
bad = 0; checked = 0
for r in picked:
    mine = pd.DataFrame(rows_from_release(r))
    theirs = lab[lab.ocid == r['ocid']]
    if theirs.empty or mine.empty:
        continue
    checked += 1
    a = mine.sort_values('lot_id').reset_index(drop=True)
    b = theirs.sort_values('lot_id').reset_index(drop=True)
    cols = ['lot_id', 'cpv', 'cpv_lot', 'method', 'value_amount', 'n_lots', 'bid_count']
    def norm(df):
        out = []
        for rec in df[cols].to_dict('records'):
            clean = {}
            for k, v in rec.items():
                if v is None or (isinstance(v, float) and v != v):
                    clean[k] = None
                elif k in ('value_amount', 'n_lots', 'bid_count'):
                    clean[k] = round(float(v), 2)
                else:
                    clean[k] = str(v)
            out.append(clean)
        return out
    if norm(a) != norm(b):
        bad += 1
        if bad <= 2:
            print('MISMATCH', r['ocid'])
            print(a[cols].head(3).to_string()); print(b[cols].head(3).to_string())
print('releases checked', checked, 'mismatched', bad)
