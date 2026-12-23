"""Multi-method comparison and leakage-free model evaluation UI page."""

from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from algorithms.registry import METHOD_REGISTRY
from core.dataset_analyzer import DatasetProfile
from core.expert_system import FeatureSelectionExpertSystem
from core.recommendation_engine import RecommendationBundle


def render_comparison(
    system: FeatureSelectionExpertSystem,
    df: pd.DataFrame,
    profile: DatasetProfile,
    rec_bundle: RecommendationBundle,
    k_selected: int,
    test_size: float,
    cv_folds: int,
    is_time_series: bool,
) -> None:
    """Compare multiple eligible feature-selection methods head-to-head."""
    st.header("Multi-Method Comparison & Evaluation")
    st.info(
        "Leakage Prevention Active: Train/test split is performed first; imputation, encoding, scaling, "
        "and feature selection are fitted strictly on training data and independently inside each CV fold."
    )

    eligible_ids = [r.method_id for r in rec_bundle.ranked_methods]
    if not eligible_ids:
        st.warning("No eligible methods available to compare under current constraints.")
        return

    default_pick = eligible_ids[: min(3, len(eligible_ids))]
    chosen_methods: List[str] = st.multiselect(
        "Select methods to benchmark:",
        options=eligible_ids,
        default=default_pick,
        format_func=lambda m: f"{METHOD_REGISTRY[m].display_name} ({METHOD_REGISTRY[m].category})",
    )

    if st.button("Run Head-to-Head Comparison", type="primary") and chosen_methods:
        rows = []
        progress = st.progress(0.0)
        for idx, mid in enumerate(chosen_methods, start=1):
            try:
                comp, sel_res = system.run_selection_and_evaluation(
                    df=df,
                    profile=profile,
                    method_id=mid,
                    k=k_selected,
                    test_size=test_size,
                    cv_folds=cv_folds,
                    is_time_series=is_time_series,
                )
                row = {
                    "Method": sel_res.method_name,
                    "Category": sel_res.category.title(),
                    "Selected Count": sel_res.n_selected_features,
                    "Reduction (%)": sel_res.reduction_pct,
                    "Selection Time (s)": sel_res.runtime_seconds,
                    "Selected Features": ", ".join(sel_res.selected_features[:8]),
                }
                if comp is not None:
                    for m_key, val in comp.selected_metrics.items():
                        row[f"Test {m_key.upper()}"] = val
                    row["CV Mean"] = comp.cv_selected_mean
                rows.append(row)
            except Exception as exc:
                st.error(f"Method '{mid}' failed: {exc}")
            progress.progress(idx / len(chosen_methods))

        if rows:
            comp_df = pd.DataFrame(rows)
            st.session_state["last_comparison_df"] = comp_df
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Plot primary metric comparison if supervised
            metric_col = "Test R2" if profile.problem_type == "regression" else "Test F1"
            if metric_col in comp_df.columns:
                fig, ax = plt.subplots(figsize=(7, 3.5))
                ax.bar(comp_df["Method"], comp_df[metric_col], color="#2b6cb0")
                ax.set_ylabel(metric_col)
                ax.set_title(f"Test {metric_col} Across Feature-Selection Methods")
                plt.xticks(rotation=25, ha="right")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
