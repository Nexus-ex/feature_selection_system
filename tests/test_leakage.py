"""Tests verifying strict data leakage prevention in preprocessing, splitting, and selection."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.evaluation import ModelEvaluator
from core.preprocessing import LeakageSafePreprocessor


class TestLeakagePrevention(unittest.TestCase):
    def test_preprocessor_fits_strictly_on_training_statistics(self) -> None:
        X_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "cat": ["x", "x", "y", None]})
        # Extreme values in test set must NOT influence training imputation or scaling parameters
        X_test = pd.DataFrame({"a": [10000.0, np.nan], "cat": ["unseen_category", None]})

        prep = LeakageSafePreprocessor(num_imputation="median", scaling="standard")
        prep.fit(X_train)
        _ = prep.transform(X_train)
        X_te_transformed = prep.transform(X_test)

        # If test median (10000) leaked, the NaN in X_test would NOT map to ~0 (standardized train median 2.0)
        self.assertAlmostEqual(float(X_te_transformed[1, 0]), 0.0, places=5)
        self.assertEqual(X_te_transformed.shape[0], 2)

    def test_time_series_split_preserves_chronological_order(self) -> None:
        df = pd.DataFrame({"t": np.arange(50), "x1": np.linspace(0, 10, 50), "y": np.linspace(1, 20, 50)})
        X_tr, X_te, _, _, _, _ = ModelEvaluator.split_train_test(
            df, target_col="y", feature_cols=["t", "x1"], problem_type="regression", test_size=0.2, is_time_series=True
        )
        self.assertLess(X_tr["t"].max(), X_te["t"].min())

    def test_group_split_never_splits_same_group_across_train_and_test(self) -> None:
        df = pd.DataFrame(
            {
                "grp": [f"G{i // 5}" for i in range(50)],
                "x1": np.random.default_rng(1).normal(size=50),
                "y": np.random.default_rng(2).normal(size=50),
            }
        )
        _, _, _, _, g_tr, g_te = ModelEvaluator.split_train_test(
            df, target_col="y", feature_cols=["x1"], problem_type="regression", test_size=0.2, group_col="grp"
        )
        assert g_tr is not None and g_te is not None
        self.assertTrue(set(g_tr).isdisjoint(set(g_te)))

    def test_duplicate_rows_removed_before_split(self) -> None:
        base = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [0, 1, 0, 1, 0, 1]})
        dup_df = pd.concat([base, base], ignore_index=True)
        X_tr, X_te, _, _, _, _ = ModelEvaluator.split_train_test(
            dup_df, target_col="y", feature_cols=["x1"], problem_type="binary_classification", test_size=0.33, deduplicate=True
        )
        self.assertEqual(len(X_tr) + len(X_te), len(base))


if __name__ == "__main__":
    unittest.main()
