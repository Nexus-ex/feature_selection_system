"""Explainable AI module with full inference traces and optional Ollama Cloud narrative."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests

from core.dataset_analyzer import DatasetProfile
from core.inference_engine import InferenceResult
from core.recommendation_engine import MethodRecommendation, RecommendationBundle


class ExplanationEngine:
    """Generates deterministic, traceable explanations and optional Ollama Cloud summaries."""

    OLLAMA_HOST = "https://ollama.com"
    OLLAMA_MODEL = "deepseek-v4.1-flash"

    def build_method_explanation(
        self,
        rec: MethodRecommendation,
        profile: DatasetProfile,
        inference_result: InferenceResult,
        alternatives: List[MethodRecommendation],
        rejected: List[MethodRecommendation],
    ) -> Dict[str, Any]:
        """Build a complete structured explanation for a recommended feature-selection method."""
        fired_map = {r.rule_id: r for r in inference_result.forward_result.fired_rules}
        supporting_details = [
            {
                "rule_id": rid,
                "rule_name": fired_map[rid].rule_name,
                "matched_conditions": fired_map[rid].matched_conditions,
                "explanation": fired_map[rid].explanation,
            }
            for rid in rec.fired_supporting_rules
            if rid in fired_map
        ]

        influencing_factors = [
            f"Problem type: {profile.problem_type}",
            f"Dataset shape: {profile.n_rows:,} rows x {profile.n_features} eligible features",
            f"Feature mix: {len(profile.numerical_features)} numerical, {len(profile.categorical_features)} categorical, {len(profile.boolean_features)} boolean",
            f"Missing values: {profile.missing_pct:.2f}% | Duplicate rows: {profile.n_duplicate_rows}",
            f"High redundancy detected: {'Yes' if profile.has_high_redundancy else 'No'} ({len(profile.redundant_pairs)} pairs)",
        ]
        if profile.problem_type in {"binary_classification", "multiclass_classification"}:
            influencing_factors.append(
                f"Target classes: {profile.n_target_classes} (imbalance ratio: {profile.imbalance_ratio:.2f}:1)"
            )

        why_selected = [
            f"Achieved heuristic suitability score of {rec.suitability_score:.1f}/100 ({rec.category} category).",
            f"Sub-scores — Data: {rec.component_scores['data_compatibility']:.2f}, "
            f"Task: {rec.component_scores['task_compatibility']:.2f}, "
            f"Compute: {rec.component_scores['computational_feasibility']:.2f}, "
            f"Interpretability: {rec.component_scores['interpretability']:.2f}, "
            f"Requirements: {rec.component_scores['requirement_compatibility']:.2f}.",
        ]
        for detail in supporting_details[:5]:
            why_selected.append(f"Rule {detail['rule_id']} ({detail['rule_name']}): {detail['explanation']}")

        alt_summaries = [
            {
                "method_id": a.method_id,
                "display_name": a.display_name,
                "suitability_score": a.suitability_score,
                "category": a.category,
            }
            for a in alternatives
            if a.method_id != rec.method_id
        ][:5]

        rej_summaries = [
            {
                "method_id": r.method_id,
                "display_name": r.display_name,
                "reasons": r.rejection_reasons,
            }
            for r in rejected
        ]

        return {
            "recommended_method": rec.display_name,
            "method_id": rec.method_id,
            "category": rec.category,
            "suitability_score": rec.suitability_score,
            "why_selected": why_selected,
            "fired_rules": supporting_details,
            "influencing_characteristics": influencing_factors,
            "required_preprocessing": rec.required_preprocessing,
            "expected_computational_cost": f"{rec.estimated_cost} ({rec.complexity_label})",
            "advantages": rec.advantages,
            "limitations": rec.limitations,
            "alternatives": alt_summaries,
            "rejected_alternatives": rej_summaries,
            "inference_chain": [
                {
                    "step": idx,
                    "rule_id": fr.rule_id,
                    "rule_name": fr.rule_name,
                    "domain": fr.domain,
                    "priority": fr.priority,
                    "confidence": fr.confidence,
                    "matched_conditions": fr.matched_conditions,
                    "asserted_facts": fr.asserted_facts,
                    "advice": fr.advice,
                }
                for idx, fr in enumerate(inference_result.forward_result.fired_rules, start=1)
            ],
        }

    def generate_ai_narrative(
        self,
        explanation_payload: Dict[str, Any],
        timeout_seconds: int = 15,
    ) -> Dict[str, Any]:
        """
        Optional Ollama Cloud explanation helper (deepseek-v4.1-flash via OLLAMA_API_KEY).
        Strictly advisory: cannot override rules, select features, or fabricate metrics.
        Falls back cleanly to deterministic local explanation whenever unavailable.
        """
        api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
        if not api_key:
            return {
                "used_ai": False,
                "provider": "local_fallback",
                "text": self._local_fallback_summary(explanation_payload),
                "status": "OLLAMA_API_KEY not configured; using deterministic local explanation.",
            }

        prompt = (
            "You are explaining the output of a deterministic Feature Selection Expert System. "
            "Do NOT invent statistics, do NOT recommend different methods than the ones listed, "
            "and do NOT claim the suitability score is a probability.\n\n"
            f"Recommended Method: {explanation_payload['recommended_method']} "
            f"(Score: {explanation_payload['suitability_score']}/100, Category: {explanation_payload['category']})\n"
            f"Dataset Characteristics: {'; '.join(explanation_payload['influencing_characteristics'])}\n"
            f"Reasons: {' '.join(explanation_payload['why_selected'][:4])}\n"
            f"Required Preprocessing: {', '.join(explanation_payload['required_preprocessing'])}\n"
            f"Advantages: {', '.join(explanation_payload['advantages'])}\n"
            f"Limitations: {', '.join(explanation_payload['limitations'])}\n\n"
            "Write a clear, educational 1-paragraph plain-English summary for a data scientist."
        )

        try:
            resp = requests.post(
                f"{self.OLLAMA_HOST}/api/chat",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=timeout_seconds,
            )
            if resp.status_code == 401 or resp.status_code == 403:
                return {
                    "used_ai": False,
                    "provider": "local_fallback",
                    "text": self._local_fallback_summary(explanation_payload),
                    "status": f"Invalid OLLAMA_API_KEY (HTTP {resp.status_code}); using local fallback.",
                }
            if resp.status_code == 429:
                return {
                    "used_ai": False,
                    "provider": "local_fallback",
                    "text": self._local_fallback_summary(explanation_payload),
                    "status": "Ollama Cloud rate limit reached (HTTP 429); using local fallback.",
                }
            if resp.status_code >= 500:
                return {
                    "used_ai": False,
                    "provider": "local_fallback",
                    "text": self._local_fallback_summary(explanation_payload),
                    "status": f"Ollama Cloud server error (HTTP {resp.status_code}); using local fallback.",
                }
            resp.raise_for_status()
            data = resp.json()
            content = (data.get("message") or {}).get("content", "").strip()
            if not content:
                return {
                    "used_ai": False,
                    "provider": "local_fallback",
                    "text": self._local_fallback_summary(explanation_payload),
                    "status": "Ollama Cloud returned an empty response; using local fallback.",
                }
            return {
                "used_ai": True,
                "provider": f"ollama:{self.OLLAMA_MODEL}",
                "text": content,
                "status": "Generated via Ollama Cloud.",
            }
        except requests.Timeout:
            return {
                "used_ai": False,
                "provider": "local_fallback",
                "text": self._local_fallback_summary(explanation_payload),
                "status": "Ollama Cloud request timed out; using local fallback.",
            }
        except Exception as exc:
            return {
                "used_ai": False,
                "provider": "local_fallback",
                "text": self._local_fallback_summary(explanation_payload),
                "status": f"Ollama Cloud unavailable ({exc}); using local fallback.",
            }

    @staticmethod
    def _local_fallback_summary(payload: Dict[str, Any]) -> str:
        method = payload["recommended_method"]
        score = payload["suitability_score"]
        cat = payload["category"]
        cost = payload["expected_computational_cost"]
        prep = "; ".join(payload["required_preprocessing"])
        adv = "; ".join(payload["advantages"][:2])
        lim = "; ".join(payload["limitations"][:2])
        return (
            f"{method} ({cat} method) is recommended with a heuristic suitability score of {score:.1f}/100 "
            f"and expected computational cost '{cost}'. Key strengths: {adv}. "
            f"Before running selection, ensure: {prep}. Keep in mind its main limitations: {lim}."
        )
