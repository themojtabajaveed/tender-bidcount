"""Guards that keep the claims in the README true.

Run: python3 -m unittest discover -s tests -v
"""
import json, os, unittest
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURES_PATH = os.path.join(ROOT, 'features_hist.parquet')

class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(FEATURES_PATH):
            raise unittest.SkipTest('features_hist.parquet not built yet: run build_labels.py, '
                                    'features.py and features_history.py first')
        cls.df = pd.read_parquet(FEATURES_PATH)

    def test_split_is_strictly_temporal(self):
        tr = self.df[self.df.split == 'train'].release_date.max()
        va = self.df[self.df.split == 'valid'].release_date.min()
        va_max = self.df[self.df.split == 'valid'].release_date.max()
        te = self.df[self.df.split == 'test'].release_date.min()
        self.assertLess(tr, va, 'validation starts before training ends')
        self.assertLess(va_max, te, 'test starts before validation ends')

    def test_no_procurement_spans_two_splits(self):
        spans = self.df.groupby('ocid').split.nunique()
        self.assertEqual(int((spans > 1).sum()), 0, 'a procurement has lots in two splits')

    def test_labels_are_positive_and_capped(self):
        self.assertTrue((self.df.bid_count >= 1).all())
        self.assertTrue((self.df.bid_count <= 1000).all(), 'outlier rule not applied')

class TestFeatures(unittest.TestCase):
    def setUp(self):
        path = os.path.join(ROOT, 'models', 'features.json')
        if not os.path.exists(path):
            raise unittest.SkipTest('models/features.json not built yet: run train_final.py first')

    def test_no_post_award_field_is_a_feature(self):
        feats = json.load(open(os.path.join(ROOT, 'models', 'features.json')))
        banned = {'award_value', 'award_date', 'n_awards', 'supplier_names', 'n_suppliers',
                  'bid_count', 'bid_source', 'status'}
        bad = [f for f in feats if f in banned]
        self.assertEqual(bad, [], 'post-award field leaked into the feature set')

    def test_dropped_feature_stays_dropped(self):
        feats = json.load(open(os.path.join(ROOT, 'models', 'features.json')))
        self.assertNotIn('tender_days', feats)

class TestMapping(unittest.TestCase):
    def test_mapping_matches_labels_on_archived_release(self):
        import gzip, sys
        sys.path.insert(0, ROOT)
        from tender_features import rows_from_release
        lab_path = os.path.join(ROOT, 'labels.parquet')
        if not os.path.exists(lab_path):
            self.skipTest('labels.parquet not built yet: run build_labels.py first')
        lab = pd.read_parquet(lab_path)
        have = set(lab.ocid)
        path = os.path.join(os.environ.get('BULK_DIR', '/tmp/tender-bulk'), '2026.jsonl.gz')
        if not os.path.exists(path):
            self.skipTest('bulk archive not present')
        with gzip.open(path, 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r.get('ocid') in have:
                    mine = pd.DataFrame(rows_from_release(r))
                    if mine.empty:
                        continue
                    theirs = lab[lab.ocid == r['ocid']]
                    self.assertEqual(len(mine), len(theirs))
                    self.assertAlmostEqual(float(mine.bid_count.sum()), float(theirs.bid_count.sum()), places=3)
                    return
        self.skipTest('no matching release found')

if __name__ == '__main__':
    unittest.main()
