"""Configurable heuristic recommendation engine with hard-constraint overrides."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from algorithms.registry import METHOD_REGISTRY, MethodSpec
from core.dataset_analyzer import DatasetProfile
from core.inference_engine import InferenceResult


DEFAULT_WEIGHTS: Dict[str, float] = {
    "wD": 0.25,  # Data compatibility
    "wT": 0.25,  # Task compatibility
    "wC": 0.20,  # Computational feasibility
    "wI": 0.15,  # Interpretability
    "wR": 0.15,  # User requirement compatibility
}


@dataclass
class MethodRecommendation:
    """Transparent recommendation record for a single feature-selection method."""

    method_id: str
    display_name: str
    category: str
    suitability_score: float  # Heuristic suitability score in [0, 100], NOT a probability
    is_eligible: bool
    component_scores: Dict[str, float]
    weights_used: Dict[str, float]
    fired_supporting_rules: List[str]
    fired_penalizing_rules: List[str]
    rejection_reasons: List[str]
    estimated_cost: str
    complexity_label: str
    required_preprocessing: List[str]
    recommended_params: Dict[str, Any]
    advantages: List[str]
    limitations: List[str]


@dataclass
class RecommendationBundle:
    """Ranked recommendations plus rejected alternatives and scoring metadata."""

    ranked_methods: List[MethodRecommendation]
    rejected_methods: List[MethodRecommendation]
    normalized_weights: Dict[str, float]
    score_disclaimer: str = (
        "Suitability scores (0-100) are transparent heuristic suitability indices computed from "
        "data/task/compute/interpretability/requirement sub-scores and expert rules—NOT statistical probabilities."
    )
    no_suitable_method: bool = False
    fallback_guidance: str = ""


class RecommendationEngine:
    """Computes transparent heuristic suitability scores while enforcing hard constraints."""

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        self.weights = self.normalize_weights(weights or DEFAULT_WEIGHTS)

    @staticmethod
    def normalize_weights(raw_weights: Dict[str, float]) -> Dict[str, float]:
        """Validate non-negative weights and normalize so wD + wT + wC + wI + wR = 1.0."""
        keys = ["wD", "wT", "wC", "wI", "wR"]
        cleaned: Dict[str, float] = {}
        for k in keys:
            v = float(raw_weights.get(k, DEFAULT_WEIGHTS[k]))
            if v < 0:
                raise ValueError(f"Weight '{k}' must be non-negative, got {v}.")
            cleaned[k] = v
        total = sum(cleaned.values())
        if total <= 0:
            raise ValueError("At least one recommendation weight must be strictly positive.")
        return {k: round(v / total, 6) for k, v in cleaned.items()}

    def recommend(
        self,
        profile: DatasetProfile,
        inference_result: InferenceResult,
        user_requirements: Optional[Dict[str, Any]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> RecommendationBundle:
        """Score, filter by hard constraints, and rank all registered feature-selection methods."""
        req = user_requirements or {}
        norm_w = self.normalize_weights(weights) if weights is not None else self.weights
        fwd = inference_result.forward_result

        ranked: List[MethodRecommendation] = []
        rejected: List[MethodRecommendation] = []

        for method_id, spec in METHOD_REGISTRY.items():
            hard_reasons = self._check_hard_constraints(spec, profile, inference_result, req)
            comp = self._compute_component_scores(spec, profile, inference_result, req)

            # Weighted linear combination in [0, 1]
            raw_score = (
                norm_w["wD"] * comp["data_compatibility"]
                + norm_w["wT"] * comp["task_compatibility"]
                + norm_w["wC"] * comp["computational_feasibility"]
                + norm_w["wI"] * comp["interpretability"]
                + norm_w["wR"] * comp["requirement_compatibility"]
            )

            # Rule support boost / penalty adjustment (transparent & bounded)
            sup_rules = [r.rule_id for r in fwd.recommended_methods.get(method_id, [])]
            pen_rules = [r.rule_id for r in fwd.penalized_methods.get(method_id, [])]
            rule_bonus = min(0.15, 0.04 * len(sup_rules))
            rule_penalty = min(0.20, 0.07 * len(pen_rules))
            final_score = max(0.0, min(1.0, raw_score + rule_bonus - rule_penalty))

            is_eligible = len(hard_reasons) == 0
            rec = MethodRecommendation(
                method_id=method_id,
                display_name=spec.display_name,
                category=spec.category,
                suitability_score=round(final_score * 100.0, 2) if is_eligible else 0.0,
                is_eligible=is_eligible,
                component_scores={k: round(v, 4) for k, v in comp.items()},
                weights_used=norm_w,
                fired_supporting_rules=sup_rules,
                fired_penalizing_rules=pen_rules,
                rejection_reasons=hard_reasons,
                estimated_cost=spec.estimated_cost,
                complexity_label=spec.complexity_label,
                required_preprocessing=list(spec.required_preprocessing),
                recommended_params=self._suggest_params(spec, profile, req),
                advantages=list(spec.advantages),
                limitations=list(spec.limitations),
            )
            if is_eligible:
                ranked.append(rec)
            else:
                rejected.append(rec)

        ranked.sort(key=lambda r: (-r.suitability_score, -len(r.fired_supporting_rules), r.method_id))
        rejected.sort(key=lambda r: r.method_id)

        no_suitable = len(ranked) == 0
        fallback_msg = ""
        if no_suitable:
            fallback_msg = (
                "All candidate feature-selection methods were rejected by hard constraints. "
                "Verify that the target variable is non-constant, at least 2 non-constant features exist, "
                "or relax execution time / memory constraints."
            )

        return RecommendationBundle(
            ranked_methods=ranked,
            rejected_methods=rejected,
            normalized_weights=norm_w,
            no_suitable_method=no_suitable,
            fallback_guidance=fallback_msg,
        )

    def _check_hard_constraints(
        self,
        spec: MethodSpec,
        profile: DatasetProfile,
        inference_result: InferenceResult,
        req: Dict[str, Any],
    ) -> List[str]:
        """Enforce hard domain, statistical, and computational constraints that override scores."""
        reasons: List[str] = []
        ptype = profile.problem_type

        # 1. Task compatibility hard check
        if ptype not in spec.supported_tasks:
            reasons.append(
                f"Incompatible with task type '{ptype}' (supports: {', '.join(spec.supported_tasks)})."
            )

        # 2. Target validity check for supervised methods
        if ptype != "unsupervised" and spec.method_id not in {"variance_threshold", "correlation_redundancy_filter"}:
            if profile.target_is_constant:
                reasons.append("Target variable is constant (only 1 unique value); supervised selection is invalid.")

        # 3. Non-negativity hard check for Chi-Square
        if spec.requires_non_negative and profile.has_negative_values:
            reasons.append(
                "Input dataset contains negative numerical values, violating Chi-Square non-negativity assumptions."
            )

        # 4. Exhaustive search hard ceiling
        max_exhaustive = int(req.get("max_exhaustive_features", 12))
        if spec.method_id == "exhaustive_selection" and profile.n_features > max_exhaustive:
            reasons.append(
                f"Feature count ({profile.n_features}) exceeds exhaustive search safety limit ({max_exhaustive})."
            )

        # 5. All features constant
        if profile.n_features > 0 and len(profile.constant_features) >= profile.n_features:
            if spec.method_id != "variance_threshold":
                reasons.append("All candidate features are constant (zero variance).")

        # 6. Hard rule-engine rejections
        for conflict in inference_result.conflicts:
            if conflict.method_id == spec.method_id and conflict.resolution == "rejected":
                reasons.append(conflict.explanation)
        if spec.method_id in inference_result.hard_rejected_methods:
            # Avoid duplicating if already added via conflict
            existing = " ".join(reasons)
            for rej_text in inference_result.hard_rejected_methods[spec.method_id]:
                if rej_text not in existing:
                    reasons.append(rej_text)

        # 7. Strict execution time limit guard for heavy wrappers
        max_time = float(req.get("max_execution_time", 60.0))
        if max_time <= 10.0 and spec.estimated_cost in {"high", "very_high"} and profile.n_features > 15:
            reasons.append(
                f"Estimated cost '{spec.estimated_cost}' exceeds strict execution time limit ({max_time}s) for {profile.n_features} features."
            )

        return reasons

    def _compute_component_scores(
        self,
        spec: MethodSpec,
        profile: DatasetProfile,
        inference_result: InferenceResult,
        req: Dict[str, Any],
    ) -> Dict[str, float]:
        # 1. Data compatibility (0..1)
        data_sc = 0.85
        if profile.has_high_redundancy:
            data_sc += 0.15 if spec.handles_redundancy else -0.15
        if profile.has_outliers and spec.method_id in {"pearson_correlation", "lasso_l1"}:
            data_sc -= 0.15
        if profile.has_outliers and spec.method_id in {"spearman_correlation", "random_forest_importance", "extra_trees_importance"}:
            data_sc += 0.10
        if len(profile.categorical_features) > 0 and len(profile.numerical_features) == 0:
            if spec.method_id in {"chi_square", "information_gain", "mutual_information"}:
                data_sc += 0.15
            elif spec.method_id in {"anova_f_test", "fisher_score"}:
                data_sc -= 0.20
        data_sc = max(0.0, min(1.0, data_sc))

        # 2. Task compatibility (0..1)
        task_sc = 1.0 if profile.problem_type in spec.supported_tasks else 0.0
        if profile.problem_type == "unsupervised" and spec.category == "unsupervised":
            task_sc = 1.0
        elif profile.problem_type != "unsupervised" and spec.method_id == "variance_threshold":
            # Variance threshold is primarily a screening step, not a complete supervised selector
            task_sc = 0.55 if len(profile.constant_features) == 0 else 0.80

        # 3. Computational feasibility (0..1)
        budget = req.get("compute_budget", "medium")
        cost_map = {"very_low": 1.0, "low": 0.90, "medium": 0.72, "high": 0.45, "very_high": 0.20}
        comp_sc = cost_map.get(spec.estimated_cost, 0.7)
        if budget == "low":
            if spec.estimated_cost in {"very_low", "low"}:
                comp_sc = min(1.0, comp_sc + 0.10)
            else:
                comp_sc = max(0.1, comp_sc - 0.30)
        elif budget == "high":
            comp_sc = min(1.0, comp_sc + 0.20)
        if profile.n_features > spec.max_recommended_features:
            comp_sc *= 0.35
        if profile.n_rows > spec.max_recommended_samples:
            comp_sc *= 0.40
        comp_sc = max(0.0, min(1.0, comp_sc))

        # 4. Interpretability (0..1)
        interp_priority = req.get("interpretability_priority", "medium")
        interp_sc = spec.interpretability_score
        if interp_priority == "low":
            interp_sc = 0.7 + 0.3 * interp_sc

        # 5. User requirement compatibility (0..1)
        req_sc = 0.75
        expect_nl = bool(req.get("expect_nonlinear", False))
        opt_goal = req.get("optimization_goal", "balanced")
        if expect_nl:
            req_sc += 0.20 if spec.handles_nonlinear else -0.20
        if opt_goal == "accuracy" and spec.category in {"wrapper", "embedded"}:
            req_sc += 0.15
        elif opt_goal == "interpretability" and spec.interpretability_score >= 0.88:
            req_sc += 0.15
        elif opt_goal == "speed" and spec.estimated_cost in {"very_low", "low"}:
            req_sc += 0.20
        if bool(req.get("redundancy_reduction_required", False)):
            req_sc += 0.15 if spec.handles_redundancy else -0.10
        if bool(req.get("auto_select_k", False)) and spec.method_id in {"rfecv", "lasso_l1", "l1_logistic", "elastic_net", "select_from_model"}:
            req_sc += 0.10
        req_sc = max(0.0, min(1.0, req_sc))

        return {
            "data_compatibility": data_sc,
            "task_compatibility": task_sc,
            "computational_feasibility": comp_sc,
            "interpretability": interp_sc,
            "requirement_compatibility": req_sc,
        }

    @staticmethod
    def _suggest_params(spec: MethodSpec, profile: DatasetProfile, req: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(spec.default_params)
        if spec.method_id in {"forward_selection", "backward_elimination", "sfs", "sbs", "rfecv", "exhaustive_selection"}:
            max_cv = 5 if profile.n_rows >= 100 else 3
            if profile.problem_type in {"binary_classification", "multiclass_classification"} and profile.min_class_count > 0:
                max_cv = max(2, min(max_cv, profile.min_class_count))
            params["cv"] = min(int(req.get("cv_folds", 3)), max_cv)
        if spec.method_id == "correlation_redundancy_filter":
            params["threshold"] = float(req.get("redundancy_threshold", 0.85))
        return params
