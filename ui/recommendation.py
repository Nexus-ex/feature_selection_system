"""Recommendation Dashboard, Inference Trace, Backward-Chaining Verifier, and AI Narrative."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from algorithms.registry import METHOD_REGISTRY
from core.dataset_analyzer import DatasetProfile
from core.expert_system import FeatureSelectionExpertSystem
from core.inference_engine import InferenceResult
from core.recommendation_engine import RecommendationBundle


def render_recommendations(
    system: FeatureSelectionExpertSystem,
    profile: DatasetProfile,
    inf_result: InferenceResult,
    rec_bundle: RecommendationBundle,
    user_requirements: Dict[str, Any],
) -> None:
    """Render ranked recommendation cards, explainable AI trace, and backward-chaining verifier."""
    st.header("Intelligent Method Recommendations")
    st.caption(rec_bundle.score_disclaimer)

    if rec_bundle.no_suitable_method:
        st.error(rec_bundle.fallback_guidance)
    else:
        st.subheader(f"Top Ranked Methods ({len(rec_bundle.ranked_methods)} Eligible)")
        for rank, rec in enumerate(rec_bundle.ranked_methods[:8], start=1):
            with st.expander(
                f"#{rank} — {rec.display_name} ({rec.category.title()}) | Suitability Score: {rec.suitability_score:.1f}/100",
                expanded=(rank == 1),
            ):
                c1, c2, c3 = st.columns(3)
                c1.metric("Suitability Score (Heuristic)", f"{rec.suitability_score:.1f} / 100")
                c2.metric("Estimated Cost", rec.estimated_cost.replace("_", " ").title())
                c3.metric("Complexity", rec.complexity_label)

                st.write("**Component Sub-Scores:**", rec.component_scores)
                st.write("**Fired Supporting Rules:**", ", ".join(rec.fired_supporting_rules) or "Scored via compatibility model")
                if rec.fired_penalizing_rules:
                    st.warning(f"Penalized by rules: {', '.join(rec.fired_penalizing_rules)}")
                st.write("**Required Preprocessing:**", "; ".join(rec.required_preprocessing))
                st.write("**Advantages:**", "; ".join(rec.advantages))
                st.write("**Limitations:**", "; ".join(rec.limitations))
                if rec.recommended_params:
                    st.write("**Recommended Parameters:**", rec.recommended_params)

        # Detailed Explainability & Optional Ollama Cloud narrative for Top Recommendation
        top_rec = rec_bundle.ranked_methods[0]
        expl = system.explainer.build_method_explanation(
            top_rec, profile, inf_result, rec_bundle.ranked_methods, rec_bundle.rejected_methods
        )
        st.subheader(f"Explainable AI Narrative — {top_rec.display_name}")
        for idx, reason in enumerate(expl["why_selected"], start=1):
            st.markdown(f"{idx}. {reason}")

        if st.button("Generate Plain-English Narrative (Ollama Cloud / Local Fallback)"):
            narrative = system.explainer.generate_ai_narrative(expl)
            st.info(narrative["text"])
            st.caption(f"Provider: {narrative['provider']} — {narrative['status']}")

    # Rejected methods
    if rec_bundle.rejected_methods:
        st.subheader(f"Rejected Methods & Hard Constraints ({len(rec_bundle.rejected_methods)})")
        rej_rows = [
            {
                "Method": r.display_name,
                "Category": r.category.title(),
                "Rejection Reasons": " | ".join(r.rejection_reasons),
            }
            for r in rec_bundle.rejected_methods
        ]
        st.dataframe(pd.DataFrame(rej_rows), use_container_width=True, hide_index=True)

    # Full forward-chaining inference trace
    with st.expander(f"Forward-Chaining Inference Trace ({len(inf_result.forward_result.fired_rules)} Rules Fired)"):
        if inf_result.conflicts:
            st.write("**Resolved Rule Conflicts:**")
            for c in inf_result.conflicts:
                st.warning(f"{c.method_id} ({c.conflict_type} -> {c.resolution}): {c.explanation}")
        trace_rows = [
            {
                "Iter": r.iteration,
                "Rule ID": r.rule_id,
                "Rule Name": r.rule_name,
                "Domain": r.domain,
                "Priority": r.priority,
                "Confidence": r.confidence,
                "Matched Conditions": " AND ".join(r.matched_conditions),
                "Advice": r.advice,
            }
            for r in inf_result.forward_result.fired_rules
        ]
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

    # Backward-chaining goal verifier
    st.subheader("Backward-Chaining Goal Verification")
    method_ids = sorted(METHOD_REGISTRY.keys())
    goal_method = st.selectbox(
        "Verify a specific feature-selection method goal:",
        options=method_ids,
        format_func=lambda m: f"{METHOD_REGISTRY[m].display_name} ({m})",
    )
    if st.button("Run Backward Chaining Check"):
        bc = system.verify_method(goal_method, profile=profile, user_requirements=user_requirements)
        if bc.is_rejected:
            st.error(f"Goal '{goal_method}' is REJECTED by rules: {', '.join(bc.rejecting_rules)}")
        elif bc.is_supported:
            st.success(f"Goal '{goal_method}' is SUPPORTED by rules: {', '.join(bc.supporting_rules)}")
        else:
            st.warning(f"Goal '{goal_method}' is not explicitly proven by current facts.")
        if bc.follow_up_questions:
            st.write("**Missing Facts / Follow-up Questions:**")
            for q in bc.follow_up_questions:
                st.markdown(f"- {q}")
        with st.expander("Backward-Chaining Proof Trace"):
            for step in bc.proof_trace:
                st.write(f"- {step}")
