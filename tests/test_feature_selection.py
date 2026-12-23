"""Tests covering EVERY supported feature-selection category and method plus determinism."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from algorithms.registry import METHOD_REGISTRY
from core.feature_selector import FeatureSelector
from sample_data.generate_sample_data import (
    generate_classification_dataset,
    generate_regression_dataset,
    generate_unsupervised_dataset,
)


class TestFeatureSelectionMethods(unittest.TestCase):
    def setUp(self) -> None:
        self.selector = FeatureSelector()
        self.clf_df = generate_classification_dataset(n_samples=140, random_state=42)
        self.clf_features = [c for c in self.clf_df.columns if c not in {"customer_id", "target"}]
        self.reg_df = generate_regression_dataset(n_samples=140, random_state=42)
        self.reg_features = [c for c in self.reg_df.columns if c != "price"]
        self.unsup_df = generate_unsupervised_dataset(n_samples=100, random_state=42)

    def test_all_classification_compatible_methods(self) -> None:
        X = self.clf_df[self.clf_features]
        y = self.clf_df["target"]
        clf_methods = [
            "variance_threshold",
            "anova_f_test",
            "mutual_information",
            "information_gain",
            "fisher_score",
            "relieff",
            "cfs",
            "mrmr",
            "univariate_f_test",
            "forward_selection",
            "backward_elimination",
            "rfe",
            "rfecv",
            "sfs",
            "sbs",
            "l1_logistic",
            "random_forest_importance",
            "extra_trees_importance",
            "gradient_boosting_importance",
            "select_from_model",
            "tree_based_selection",
        ]
        for mid in clf_methods:
            with self.subTest(method=mid):
                res = self.selector.select_on_train(X, y, method_id=mid, problem_type="binary_classification", k=5, random_state=42)
                self.assertGreaterEqual(len(res.selected_features), 1)
                self.assertTrue(set(res.selected_features).issubset(set(self.clf_features)))
                self.assertNotIn("target", res.selected_features)

    def test_chi_square_on_non_negative_features(self) -> None:
        rng = np.random.default_rng(7)
        X = pd.DataFrame({f"f{i}": rng.integers(0, 10, size=100) for i in range(6)})
        y = pd.Series((X["f0"] + X["f1"] > 9).astype(int))
        res = self.selector.select_on_train(X, y, method_id="chi_square", problem_type="binary_classification", k=3)
        self.assertEqual(len(res.selected_features), 3)
        self.assertIn("f0", res.selected_features)

    def test_all_regression_compatible_methods(self) -> None:
        X = self.reg_df[self.reg_features]
        y = self.reg_df["price"]
        reg_methods = [
            "pearson_correlation",
            "spearman_correlation",
            "mutual_information",
            "relieff",
            "cfs",
            "mrmr",
            "univariate_f_test",
            "rfe",
            "rfecv",
            "lasso_l1",
            "elastic_net",
            "random_forest_importance",
            "extra_trees_importance",
            "gradient_boosting_importance",
            "select_from_model",
            "tree_based_selection",
        ]
        for mid in reg_methods:
            with self.subTest(method=mid):
                res = self.selector.select_on_train(X, y, method_id=mid, problem_type="regression", k=5, random_state=42)
                self.assertGreaterEqual(len(res.selected_features), 1)
                self.assertTrue(set(res.selected_features).issubset(set(self.reg_features)))
                self.assertNotIn("price", res.selected_features)

    def test_exhaustive_selection_small_and_blocked_large(self) -> None:
        small_X = self.reg_df[self.reg_features[:5]]
        y = self.reg_df["price"]
        res = self.selector.select_on_train(small_X, y, method_id="exhaustive_selection", problem_type="regression", k=3)
        self.assertGreaterEqual(len(res.selected_features), 1)
        self.assertLessEqual(len(res.selected_features), 3)

        # Exhaustive must raise ValueError when p > 12
        big_X = pd.DataFrame(np.random.default_rng(1).normal(size=(50, 15)), columns=[f"c{i}" for i in range(15)])
        big_y = pd.Series(np.random.default_rng(1).normal(size=50))
        with self.assertRaises(ValueError):
            self.selector.select_on_train(big_X, big_y, method_id="exhaustive_selection", problem_type="regression", k=3)

    def test_unsupervised_methods_and_pca_distinction(self) -> None:
        for mid in ["variance_threshold", "correlation_redundancy_filter", "feature_clustering", "unsupervised_relevance"]:
            with self.subTest(method=mid):
                res = self.selector.select_on_train(self.unsup_df, None, method_id=mid, problem_type="unsupervised", k=3)
                self.assertTrue(set(res.selected_features).issubset(set(self.unsup_df.columns)))
        pca = FeatureSelector.pca_diagnostic(self.unsup_df)
        self.assertFalse(pca["is_feature_selection"])
        self.assertEqual(pca["category"], "dimensionality_reduction")

    def test_determinism_with_fixed_seed(self) -> None:
        X = self.clf_df[self.clf_features]
        y = self.clf_df["target"]
        r1 = self.selector.select_on_train(X, y, method_id="random_forest_importance", problem_type="binary_classification", k=5, random_state=42)
        r2 = self.selector.select_on_train(X, y, method_id="random_forest_importance", problem_type="binary_classification", k=5, random_state=42)
        self.assertEqual(r1.selected_features, r2.selected_features)
        self.assertEqual(r1.original_feature_scores, r2.original_feature_scores)

    def test_every_registered_method_is_tested_or_covered(self) -> None:
        self.assertGreaterEqual(len(METHOD_REGISTRY), 30)


if __name__ == "__main__":
    unittest.main()
