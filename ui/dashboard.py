"""Dashboard and Feature Ranking UI view."""

from __future__ import annotations

from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.dataset_analyzer import DatasetProfile
from core.evaluation import EvaluationComparison
from core.feature_selector import FeatureSelectionRunResult
from core.recommendation_engine import RecommendationBundle


def render_dashboard(
    profile: DatasetProfile,
    rec_bundle: RecommendationBundle,
    sel_result: Optional[FeatureSelectionRunResult],
    eval_comp: Optional[EvaluationComparison],
) -> None:
    """Render overview metrics, alerts, top recommendation summary, and feature rankings."""
    st.header("Executive Dashboard")

    top_rec = rec_bundle.ranked_methods[0] if rec_bundle.ranked_methods else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Rows", f"{profile.n_rows:,}")
    c2.metric("Eligible Features", f"{profile.n_features}")
    c3.metric("Missing Values", f"{profile.missing_pct:.2f}%")
    if profile.problem_type in {"binary_classification", "multiclass_classification"}:
        c4.metric("Target Classes", f"{profile.n_target_classes}")
    else:
        c4.metric("Problem Type", profile.problem_type.replace("_", " ").title())

    c5, c6, c7 = st.columns(3)
    c5.metric(
        "Top Recommended Method",
        top_rec.display_name if top_rec else "None Eligible",
        f"Score: {top_rec.suitability_score:.1f}/100" if top_rec else "Check constraints",
    )
    c6.metric(
        "Selected Features",
        f"{sel_result.n_selected_features}" if sel_result else "Not run yet",
    )
    c7.metric(
        "Feature Reduction",
        f"{sel_result.reduction_pct:.1f}%" if sel_result else "—",
    )

    # Active data-quality and leakage alerts
    if profile.potential_leakage_columns:
        st.error(
            "Potential Target Leakage Detected: "
            + ", ".join(
                f"{item['column']} ({'; '.join(item['reasons'])})"
                for item in profile.potential_leakage_columns
            )
            + ". Exclude leakage columns in the sidebar before finalizing selection."
        )
    if profile.constant_features:
        st.warning(f"Constant (zero-variance) features detected: {', '.join(profile.constant_features)}")
    if profile.target_has_missing:
        st.warning("Target column contains missing values; those rows are excluded before supervised splitting.")
    if profile.n_duplicate_rows > 0:
        st.info(f"Detected {profile.n_duplicate_rows} duplicate rows; deduplicated before train/test splitting to prevent leakage.")

    if sel_result is not None:
        st.subheader(f"Feature Ranking — {sel_result.method_name}")
        if sel_result.warnings:
            for w in sel_result.warnings:
                st.warning(w)
        st.dataframe(sel_result.ranking_table, use_container_width=True, hide_index=True)

        # Horizontal bar chart of top 20 feature scores
        top_df = sel_result.ranking_table.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.32 * len(top_df))))
        colors = ["#1f77b4" if s == "Selected" else "#b0b8c1" for s in top_df["Status"]]
        ax.barh(top_df["Feature"], top_df["Score"], color=colors)
        ax.set_xlabel("Feature Score")
        ax.set_title(f"Top Features ({sel_result.method_name})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if eval_comp is not None:
        st.subheader("Baseline vs. Selected Features Performance")
        rows = []
        for metric_name, base_val in eval_comp.baseline_metrics.items():
            sel_val = eval_comp.selected_metrics.get(metric_name)
            delta = eval_comp.metric_deltas.get(metric_name, 0.0)
            rows.append(
                {
                    "Metric": metric_name.upper(),
                    "Baseline (All Features)": base_val,
                    "Selected Features": sel_val,
                    "Delta": f"{delta:+.5f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            f"Validation strategy: {eval_comp.cv_strategy} | "
            f"CV Baseline: {eval_comp.cv_baseline_mean} | CV Selected: {eval_comp.cv_selected_mean} | "
            f"{eval_comp.note}"
        )
