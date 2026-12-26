"""Grade the forward log against published award data.

Matches each forecast row to the latest known bid count for the same procurement and lot.
Rows with no award yet are counted as ungraded, which is the normal state for recent tenders.
"""
import glob, json, os
import numpy as np, pandas as pd

def main():
    lab = pd.read_parquet('labels.parquet')
    lab = lab[lab.bid_count.notna()].copy()
    lab['lot_id'] = lab.lot_id.astype(str)
    key = lab.set_index(['ocid', 'lot_id']).bid_count.to_dict()
    rows = []
    for path in sorted(glob.glob('forecasts/forecast-*.jsonl')):
        for line in open(path):
            rec = json.loads(line)
            rec['actual'] = key.get((rec['ocid'], str(rec['lot_id'])))
            rec['source'] = os.path.basename(path)
            rows.append(rec)
    if not rows:
        print('no forecasts yet'); return
    d = pd.DataFrame(rows)
    graded = d[d.actual.notna()]
    print('forecast rows %d, graded %d (%.1f%%), ungraded %d'
          % (len(d), len(graded), 100 * len(graded) / len(d), len(d) - len(graded)))
    if len(graded):
        err = np.abs(np.log1p(graded.actual) - np.log1p(graded.pred_median_bids))
        print('MAE of log-bids on graded rows %.4f' % err.mean())
        print('P(single bid) Brier on graded rows %.4f' % ((graded.p_single_bid - (graded.actual == 1)) ** 2).mean())
        thr = graded.pred_median_bids.quantile(0.1)
        sel = graded[graded.pred_median_bids <= thr]
        print('bottom decile: actual <=2 bids in %.1f%%' % (100 * (sel.actual <= 2).mean()))

if __name__ == '__main__':
    main()
