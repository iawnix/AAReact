"""Regression checks for fold isolation and frozen feature transformations."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'script'))
from tune_data_all4 import fit_selector, transform, prepare_folds, fold_matrices


class SelectionTests(unittest.TestCase):
    def test_filter_and_saved_transform(self):
        x = np.column_stack([np.arange(12), np.ones(12), np.full(12, np.nan),
                             np.full(12, 1e40), np.arange(12), np.full(12, 60), np.full(12, 5)])
        labels = ['signal', 'constant', 'nan_column', 'huge', 'CAT_Ipc', 'TEMP', 'PRESSURE']
        ids = [str(i) for i in range(12)]
        selector = fit_selector(x, np.arange(12), labels, 'rdkit', ids, 1)
        self.assertEqual(selector['selected_features'], ['signal', 'TEMP', 'PRESSURE'])
        selector = json.loads(json.dumps(selector))
        # Input column order need not match: the saved label order is authoritative.
        frame = pd.DataFrame(x, index=ids, columns=labels).loc[:, labels[::-1]]
        np.testing.assert_array_equal(transform(frame, ids, selector), x[:, [0, 5, 6]])
        frame.loc['0', 'signal'] = np.nan
        with self.assertRaises(ValueError):
            transform(frame, ids, selector)

    def test_validation_labels_do_not_affect_own_fold_selector(self):
        rng = np.random.default_rng(4)
        names = [str(i) for i in range(40)]
        master = pd.DataFrame(dict(DDG=rng.normal(size=40), BATCH=[0] * 30 + [2] * 10,
                                   TEMP=[60.] * 40, PRESSURE=[5.] * 40), index=names)
        frame = pd.DataFrame(rng.normal(size=(40, 8)), index=names,
                             columns=[f'f{i}' for i in range(8)])
        frame['TEMP'], frame['PRESSURE'] = 60., 5.
        ids = dict(train=names)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'a', Path(tmp) / 'b'
            folds = prepare_folds(master, ids, {'rdkit': frame}, 5, 1, {'rdkit': 2}, first)
            membership = json.loads((first / 'cv_splits.json').read_text())
            val_ids = membership[0]['validation_ids']
            # Make the held-out rows entirely different, including their features/labels.
            changed = master.copy()
            changed.loc[val_ids, 'DDG'] = 1e6
            changed_frame = frame.copy()
            changed_frame.loc[val_ids, 'f0'] = 1e9
            prepare_folds(changed, ids, {'rdkit': changed_frame}, 5, 1, {'rdkit': 2}, second)
            a = json.loads((first / 'fold_selectors/0/rdkit.json').read_text())
            b = json.loads((second / 'fold_selectors/0/rdkit.json').read_text())
            self.assertEqual(a, b)
            self.assertFalse(set(a['fit_ids']) & set(val_ids))
            self.assertEqual(sorted(v for f in membership for v in f['validation_ids']), sorted(names))
            for f in membership:
                self.assertEqual(master.loc[f['validation_ids'], 'BATCH'].eq(2).sum(), 2)
            x, v = fold_matrices(folds[0], 'rdkit')
            self.assertEqual(x.shape, (32, 4))
            self.assertEqual(v.shape, (8, 4))


if __name__ == '__main__':
    unittest.main()
