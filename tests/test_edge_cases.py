"""Extensive edge-case tests across dataset, statistical, algorithmic, and expert-system layers."""

import io
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.expert_system import FeatureSelectionExpertSystem
from core.feature_selector import FeatureSelector
from core.validation import DatasetValidator, ValidationError


class TestEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        self.system = FeatureSelectionExpertSystem()

    def test_empty_and_unsupported_files(self) -> None:
        with self.assertRaises(ValidationError):
            DatasetValidator.load_file(io.BytesIO(b""), filename="empty.csv")
        with self.assertRaises(ValidationError):
            DatasetValidator.load_file(io.BytesIO(b"abc"), filename="data.txt")
        with self.assertRaises(ValidationError):
            DatasetValidator.load_file(io.BytesIO(b"\x00\x01\x02"), filename="corrupt.parquet")

    def test_empty_single_row_and_all_missing_dataframes(self) -> None:
        self.assertFalse(DatasetValidator.validate_dataframe(pd.DataFrame()).is_valid)
        self.assertFalse(DatasetValidator.validate_dataframe(pd.DataFrame({"a": [1], "y": [0]}), target_col="y").is_valid)
        all_nan = pd.DataFrame({"a": [np.nan, np.nan], "y": [np.nan, np.nan]})
        self.assertFalse(DatasetValidator.validate_dataframe(all_nan, target_col="y").is_valid)

    def test_duplicate_column_names_and_infinite_values(self) -> None:
        df = pd.DataFrame([[1.0, 2.0, 0], [np.inf, 3.0, 1], [4.0, -np.inf, 0], [5.0, 6.0, 1]], columns=["x", "x", "y"])
        clean_df, mapping = DatasetValidator.deduplicate_columns(df)
        self.assertEqual(len(set(clean_df.columns)), 3)
        self.assertTrue(len(mapping) > 0)
        prof = self.system.analyze_dataset(clean_df, target_col="y")
        self.assertTrue(prof.has_infinite_values)

    def test_constant_target_rejects_supervised_methods(self) -> None:
        df = pd.DataFrame({"x1": [1, 2, 3, 4, 5], "x2": [5, 4, 3, 2, 1], "y": [1, 1, 1, 1, 1]})
        prof = self.system.analyze_dataset(df, target_col="y")
        self.assertTrue(prof.target_is_constant)
        _, bundle = self.system.recommend(prof)
        elig_ids = {r.method_id for r in bundle.ranked_methods}
        self.assertNotIn("mutual_information", elig_ids)
        self.assertNotIn("random_forest_importance", elig_ids)

    def test_all_features_constant(self) -> None:
        df = pd.DataFrame({"c1": [3, 3, 3, 3, 3], "c2": [7, 7, 7, 7, 7], "y": [0, 1, 0, 1, 0]})
        prof = self.system.analyze_dataset(df, target_col="y")
        _, bundle = self.system.recommend(prof)
        elig_ids = {r.method_id for r in bundle.ranked_methods}
        self.assertNotIn("anova_f_test", elig_ids)

    def test_invalid_k_parameters(self) -> None:
        with self.assertRaises(ValidationError):
            DatasetValidator.validate_k(0, 5)
        with self.assertRaises(ValidationError):
            DatasetValidator.validate_k(-3, 5)
        k_clamped, warn = DatasetValidator.validate_k(20, 5)
        self.assertEqual(k_clamped, 5)
        self.assertIsNotNone(warn)

    def test_negative_values_rejected_by_chi_square(self) -> None:
        df = pd.DataFrame({"x1": [-5.0, -1.0, 2.0, 4.0, -2.0, 3.0], "x2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [0, 1, 0, 1, 0, 1]})
        sel = FeatureSelector()
        with self.assertRaises(ValueError):
            sel.select_on_train(df[["x1", "x2"]], df["y"], method_id="chi_square", problem_type="binary_classification", k=1)


if __name__ == "__main__":
    unittest.main()
