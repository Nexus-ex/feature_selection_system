"""Tests for model evaluation, metrics, exports, and Ollama local fallback."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.expert_system import FeatureSelectionExpertSystem
from sample_data.generate_sample_data import generate_classification_dataset, generate_regression_dataset
from ui.report_generator import build_html_report, build_pdf_report_bytes, build_recommendation_json


class TestEvaluationAndExports(unittest.TestCase):
    def setUp(self) -> None:
        self.system = FeatureSelectionExpertSystem()

    def test_classification_evaluation_and_exports(self) -> None:
        df = generate_classification_dataset(n_samples=160, random_state=42)
        prof = self.system.analyze_dataset(df, target_col="target", excluded_cols=["customer_id"])
        inf, bundle = self.system.recommend(prof)
        comp, sel = self.system.run_selection_and_evaluation(
            df, prof, method_id="mutual_information", k=6, cv_folds=3
        )
        assert comp is not None
        for key in ["accuracy", "precision", "recall", "f1"]:
            self.assertIn(key, comp.baseline_metrics)
            self.assertIn(key, comp.selected_metrics)
        self.assertIsNotNone(comp.confusion_matrix)
        self.assertEqual(comp.n_features_selected, 6)

        # Verify JSON, HTML, and PDF exports
        j_str = build_recommendation_json(prof, inf, bundle, sel, comp)
        parsed = json.loads(j_str)
        self.assertIn("ranked_recommendations", parsed)
        html_str = build_html_report(prof, inf, bundle, sel, comp)
        self.assertIn("Feature Selection Expert System", html_str)
        pdf_bytes = build_pdf_report_bytes(prof, inf, bundle, sel, comp)
        if pdf_bytes is not None:
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_regression_evaluation(self) -> None:
        df = generate_regression_dataset(n_samples=160, random_state=42)
        prof = self.system.analyze_dataset(df, target_col="price")
        comp, sel = self.system.run_selection_and_evaluation(df, prof, method_id="lasso_l1", k=5, cv_folds=3)
        assert comp is not None
        for key in ["mae", "mse", "rmse", "r2"]:
            self.assertIn(key, comp.selected_metrics)

    def test_ollama_local_fallback_without_api_key(self) -> None:
        old_key = os.environ.pop("OLLAMA_API_KEY", None)
        try:
            df = generate_classification_dataset(n_samples=120, random_state=42)
            prof = self.system.analyze_dataset(df, target_col="target", excluded_cols=["customer_id"])
            inf, bundle = self.system.recommend(prof)
            expl = self.system.explainer.build_method_explanation(
                bundle.ranked_methods[0], prof, inf, bundle.ranked_methods, bundle.rejected_methods
            )
            nar = self.system.explainer.generate_ai_narrative(expl)
            self.assertFalse(nar["used_ai"])
            self.assertEqual(nar["provider"], "local_fallback")
            self.assertTrue(len(nar["text"]) > 20)
        finally:
            if old_key is not None:
                os.environ["OLLAMA_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
