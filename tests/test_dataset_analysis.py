"""Tests for DatasetAnalyzer: types, missingness, redundancy, leakage, and problem classification."""

import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.dataset_analyzer import DatasetAnalyzer
from sample_data.generate_sample_data import (
    generate_classification_dataset,
    generate_regression_dataset,
    generate_unsupervised_dataset,
)


class TestDatasetAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = DatasetAnalyzer(redundancy_threshold=0.85)

    def test_classification_profile_and_leakage_detection(self) -> None:
        df = generate_classification_dataset(n_samples=250, random_state=42, include_leakage=True)
        prof = self.analyzer.analyze(df, target_col="target", excluded_cols=["customer_id"])

        self.assertEqual(prof.problem_type, "binary_classification")
        self.assertEqual(prof.n_target_classes, 2)
        self.assertIn("constant_flag", prof.constant_features)
        self.assertIn("customer_id", prof.id_columns)
        self.assertTrue(prof.has_high_redundancy)
        self.assertGreater(prof.missing_pct, 0.0)
        leak_cols = [item["column"] for item in prof.potential_leakage_columns]
        self.assertIn("post_outcome_leak", leak_cols)

    def test_regression_profile(self) -> None:
        df = generate_regression_dataset(n_samples=250, random_state=42)
        prof = self.analyzer.analyze(df, target_col="price")
        self.assertEqual(prof.problem_type, "regression")
        self.assertIn("zero_var_col", prof.constant_features)
        self.assertTrue(prof.has_high_redundancy)
        self.assertIn("price", prof.suggested_targets)

    def test_unsupervised_profile(self) -> None:
        df = generate_unsupervised_dataset(n_samples=120, random_state=42)
        prof = self.analyzer.analyze(df, target_col=None)
        self.assertEqual(prof.problem_type, "unsupervised")
        self.assertEqual(prof.n_target_classes, 0)
        self.assertIn("const_sensor", prof.constant_features)


if __name__ == "__main__":
    unittest.main()
