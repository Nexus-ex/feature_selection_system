"""Tests for Forward Chaining, Backward Chaining, Conflict Resolution, and Recommendation Ranking."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.expert_system import FeatureSelectionExpertSystem
from core.recommendation_engine import RecommendationEngine
from sample_data.generate_sample_data import generate_classification_dataset, generate_regression_dataset


class TestInferenceAndRecommendations(unittest.TestCase):
    def setUp(self) -> None:
        self.system = FeatureSelectionExpertSystem()

    def test_forward_chaining_classification(self) -> None:
        df = generate_classification_dataset(n_samples=200, random_state=42)
        profile = self.system.analyze_dataset(df, target_col="target", excluded_cols=["customer_id"])
        inf, bundle = self.system.recommend(profile, user_requirements={"expect_nonlinear": True})

        self.assertFalse(inf.no_rules_matched)
        self.assertGreaterEqual(len(inf.forward_result.fired_rules), 5)
        self.assertFalse(inf.forward_result.iteration_limit_reached)
        self.assertGreater(len(bundle.ranked_methods), 5)

        # Regression-only methods must be hard-rejected
        rej_ids = {r.method_id for r in bundle.rejected_methods}
        self.assertIn("lasso_l1", rej_ids)
        self.assertIn("pearson_correlation", rej_ids)

    def test_forward_chaining_regression_hard_constraints(self) -> None:
        df = generate_regression_dataset(n_samples=200, random_state=42)
        profile = self.system.analyze_dataset(df, target_col="price")
        inf, bundle = self.system.recommend(profile, user_requirements={"interpretability_priority": "high"})

        rej_ids = {r.method_id for r in bundle.rejected_methods}
        self.assertIn("chi_square", rej_ids)
        self.assertIn("anova_f_test", rej_ids)
        self.assertIn("l1_logistic", rej_ids)
        # Weight normalization sum == 1.0
        self.assertAlmostEqual(sum(bundle.normalized_weights.values()), 1.0, places=4)

    def test_backward_chaining_supported_rejected_and_missing_facts(self) -> None:
        # Missing facts inquiry
        bc_missing = self.system.verify_method("mutual_information", facts_override={})
        self.assertFalse(bc_missing.is_supported)
        self.assertGreater(len(bc_missing.missing_facts), 0)
        self.assertGreater(len(bc_missing.follow_up_questions), 0)

        # Supported case
        bc_ok = self.system.verify_method(
            "mutual_information",
            facts_override={
                "problem_type": "binary_classification",
                "has_numerical_features": True,
                "expect_nonlinear": True,
            },
        )
        self.assertTrue(bc_ok.is_supported)
        self.assertFalse(bc_ok.is_rejected)
        self.assertGreater(len(bc_ok.supporting_rules), 0)

        # Rejected case (exhaustive on 25 features)
        bc_rej = self.system.verify_method(
            "exhaustive_selection",
            facts_override={"n_features": 25, "problem_type": "regression"},
        )
        self.assertTrue(bc_rej.is_rejected)
        self.assertIn("FS019", bc_rej.rejecting_rules)

    def test_weight_normalization_validation(self) -> None:
        w = RecommendationEngine.normalize_weights({"wD": 2, "wT": 2, "wC": 1, "wI": 0, "wR": 0})
        self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
        with self.assertRaises(ValueError):
            RecommendationEngine.normalize_weights({"wD": -1, "wT": 1, "wC": 1, "wI": 1, "wR": 1})


if __name__ == "__main__":
    unittest.main()
