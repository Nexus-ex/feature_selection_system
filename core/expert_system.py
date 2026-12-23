"""High-level FeatureSelectionExpertSystem facade connecting all core subsystems."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from core.backward_chaining import BackwardChainingResult
from core.dataset_analyzer import DatasetAnalyzer, DatasetProfile
from core.evaluation import EvaluationComparison, ModelEvaluator
from core.explanation_engine import ExplanationEngine
from core.feature_selector import FeatureSelectionRunResult, FeatureSelector
from core.inference_engine import InferenceEngine, InferenceResult
from core.knowledge_base import KnowledgeBase
from core.recommendation_engine import RecommendationBundle, RecommendationEngine


class FeatureSelectionExpertSystem:
    """End-to-end orchestrator for dataset analysis, rule inference, recommendation, selection, and evaluation."""

    def __init__(self, kb_dir: Optional[str] = None, weights: Optional[Dict[str, float]] = None) -> None:
        self.kb = KnowledgeBase(kb_dir=kb_dir)
        self.analyzer = DatasetAnalyzer()
        self.inference_engine = InferenceEngine(self.kb)
        self.recommendation_engine = RecommendationEngine(weights=weights)
        self.selector = FeatureSelector()
        self.evaluator = ModelEvaluator()
        self.explainer = ExplanationEngine()

    def analyze_dataset(
        self,
        df: pd.DataFrame,
        target_col: Optional[Union[str, List[str]]] = None,
        excluded_cols: Optional[List[str]] = None,
        problem_type_override: Optional[str] = None,
        redundancy_threshold: float = 0.85,
    ) -> DatasetProfile:
        self.analyzer.redundancy_threshold = redundancy_threshold
        return self.analyzer.analyze(
            df,
            target_col=target_col,
            excluded_cols=excluded_cols,
            problem_type_override=problem_type_override,
        )

    def recommend(
        self,
        profile: DatasetProfile,
        user_requirements: Optional[Dict[str, Any]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[InferenceResult, RecommendationBundle]:
        facts = profile.to_facts(user_requirements=user_requirements)
        inf_res = self.inference_engine.infer(facts)
        rec_bundle = self.recommendation_engine.recommend(
            profile, inf_res, user_requirements=user_requirements, weights=weights
        )
        return inf_res, rec_bundle

    def verify_method(
        self,
        method_id: str,
        profile: Optional[DatasetProfile] = None,
        facts_override: Optional[Dict[str, Any]] = None,
        user_requirements: Optional[Dict[str, Any]] = None,
    ) -> BackwardChainingResult:
        facts = profile.to_facts(user_requirements=user_requirements) if profile is not None else {}
        if facts_override:
            facts.update(facts_override)
        return self.inference_engine.verify_goal(method_id, facts)

    def run_selection_and_evaluation(
        self,
        df: pd.DataFrame,
        profile: DatasetProfile,
        method_id: str,
        k: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        test_size: float = 0.2,
        cv_folds: int = 3,
        is_time_series: bool = False,
        group_col: Optional[str] = None,
        estimator_name: str = "auto",
        random_state: int = 42,
    ) -> Tuple[Optional[EvaluationComparison], FeatureSelectionRunResult]:
        """Run leakage-free selection (and model evaluation when supervised)."""
        if profile.problem_type == "unsupervised" or not profile.target_column:
            sel_res = self.selector.select_on_train(
                df[profile.feature_columns],
                None,
                method_id=method_id,
                problem_type="unsupervised",
                k=k,
                params=params,
                random_state=random_state,
            )
            return None, sel_res

        target_col = profile.target_column[0] if isinstance(profile.target_column, list) else profile.target_column
        return self.evaluator.evaluate_comparison(
            df=df,
            target_col=target_col,
            feature_cols=profile.feature_columns,
            method_id=method_id,
            problem_type=profile.problem_type,
            k=k,
            params=params,
            test_size=test_size,
            cv_folds=cv_folds,
            is_time_series=is_time_series,
            group_col=group_col,
            estimator_name=estimator_name,
            random_state=random_state,
        )
