"""Streamlit entry point for the Intelligent Feature Selection Expert System."""

from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st

# Ensure local project imports resolve cleanly regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from algorithms.registry import METHOD_REGISTRY
from core.expert_system import FeatureSelectionExpertSystem
from core.validation import DatasetValidator, ValidationError
from sample_data.generate_sample_data import (
    generate_classification_dataset,
    generate_regression_dataset,
    generate_unsupervised_dataset,
)
from ui.comparison import render_comparison
from ui.dashboard import render_dashboard
from ui.dataset_explorer import render_dataset_explorer
from ui.knowledge_base import render_knowledge_base_explorer
from ui.recommendation import render_recommendations
from ui.report_generator import render_report_generator


@st.cache_resource
def get_expert_system() -> FeatureSelectionExpertSystem:
    """Cache stateless knowledge base and engine definitions safely."""
    return FeatureSelectionExpertSystem()


def main() -> None:
    st.set_page_config(
        page_title="Feature Selection Expert System",
        page_icon="🧠",
        layout="wide",
    )
    st.title("Intelligent Feature Selection Expert System")
    st.caption(
        "Rule-Based Reasoning (112 Expert Rules) · Statistical Analysis · Leakage-Free ML Evaluation"
    )

    system = get_expert_system()

    # ---------------- SIDEBAR: DATA & WIZARD CONFIGURATION ----------------
    st.sidebar.header("1. Dataset Input")
    data_source = st.sidebar.radio(
        "Choose Data Source",
        ["Upload File (CSV/Excel/Parquet)", "Sample: Classification", "Sample: Regression", "Sample: Unsupervised"],
    )

    df: pd.DataFrame | None = None
    if data_source == "Upload File (CSV/Excel/Parquet)":
        uploaded = st.sidebar.file_uploader("Upload Dataset", type=["csv", "xlsx", "xls", "parquet"])
        if uploaded is not None:
            try:
                df = DatasetValidator.load_file(uploaded, filename=uploaded.name)
            except ValidationError as exc:
                st.error(f"Dataset Load Error: {exc}")
                return
    elif data_source == "Sample: Classification":
        df = generate_classification_dataset(n_samples=400, random_state=42, include_leakage=False)
    elif data_source == "Sample: Regression":
        df = generate_regression_dataset(n_samples=400, random_state=42)
    else:
        df = generate_unsupervised_dataset(n_samples=250, random_state=42)

    if df is None:
        st.info("Upload a CSV, Excel, or Parquet file—or pick a sample dataset in the sidebar—to begin.")
        return

    df, dup_col_map = DatasetValidator.deduplicate_columns(df)
    if dup_col_map:
        st.sidebar.warning(f"Renamed duplicate columns: {dup_col_map}")

    # Target selection (suggested, never assumed without user confirmation)
    st.sidebar.header("2. Target & Column Scope")
    suggested = system.analyzer.infer_likely_targets(df)
    target_options = ["None (Unsupervised Mode)"] + list(df.columns)
    default_target_idx = 0
    if data_source == "Sample: Classification" and "target" in df.columns:
        default_target_idx = target_options.index("target")
    elif data_source == "Sample: Regression" and "price" in df.columns:
        default_target_idx = target_options.index("price")
    if suggested:
        st.sidebar.caption(f"Suggested target candidates (confirm below): {', '.join(suggested[:3])}")

    chosen_target_label = st.sidebar.selectbox("Confirm Target Column", target_options, index=default_target_idx)
    target_col = None if chosen_target_label == "None (Unsupervised Mode)" else chosen_target_label

    problem_override = st.sidebar.selectbox(
        "Problem Type",
        ["auto", "binary_classification", "multiclass_classification", "regression", "unsupervised"],
    )

    non_target_cols = [c for c in df.columns if c != target_col]
    # Pre-check likely ID columns as recommended exclusions without forcing
    prelim_profile = system.analyze_dataset(df, target_col=target_col, problem_type_override=problem_override)
    default_excl = [c for c in prelim_profile.id_columns if c in non_target_cols]
    excluded_cols = st.sidebar.multiselect(
        "Exclude Columns (IDs, Dates, Leakage, Irrelevant)",
        options=non_target_cols,
        default=default_excl,
    )

    # Expert System Wizard Requirements
    st.sidebar.header("3. Expert System Wizard")
    opt_goal = st.sidebar.selectbox("Primary Goal", ["balanced", "accuracy", "interpretability", "speed"])
    interp_prio = st.sidebar.selectbox("Interpretability Priority", ["medium", "high", "low"])
    compute_budget = st.sidebar.selectbox("Computational Budget", ["medium", "high", "low"])
    expect_nonlinear = st.sidebar.checkbox("Expect Nonlinear Relationships", value=True)
    redundancy_req = st.sidebar.checkbox("Redundancy Reduction Required", value=True)
    reduction_mandatory = st.sidebar.checkbox("Strict Feature Reduction Mandatory", value=False)
    is_time_series = st.sidebar.checkbox("Time-Series Data (Use TimeSeriesSplit)", value=False)
    redundancy_thr = st.sidebar.slider("Redundancy Correlation Threshold", 0.50, 0.99, 0.85, 0.01)
    max_exec_time = st.sidebar.number_input("Max Execution Time (s)", min_value=5, max_value=600, value=60)

    # Scoring weights
    with st.sidebar.expander("Recommendation Scoring Weights"):
        wD = st.slider("Data Compatibility (wD)", 0.0, 1.0, 0.25, 0.05)
        wT = st.slider("Task Compatibility (wT)", 0.0, 1.0, 0.25, 0.05)
        wC = st.slider("Compute Feasibility (wC)", 0.0, 1.0, 0.20, 0.05)
        wI = st.slider("Interpretability (wI)", 0.0, 1.0, 0.15, 0.05)
        wR = st.slider("Requirements (wR)", 0.0, 1.0, 0.15, 0.05)
        weights = {"wD": wD, "wT": wT, "wC": wC, "wI": wI, "wR": wR}

    # Validate & analyze dataset
    val_report = DatasetValidator.validate_dataframe(df, target_col=target_col, excluded_cols=excluded_cols)
    if not val_report.is_valid:
        for err in val_report.errors:
            st.error(err)
        return
    for w in val_report.warnings:
        st.sidebar.warning(w)

    profile = system.analyze_dataset(
        df,
        target_col=target_col,
        excluded_cols=excluded_cols,
        problem_type_override=problem_override,
        redundancy_threshold=redundancy_thr,
    )

    n_avail = max(1, profile.n_features)
    k_selected = st.sidebar.slider(
        "Number of Features to Select (k)",
        min_value=1,
        max_value=n_avail,
        value=max(1, min(n_avail, int(round(n_avail * 0.5)))),
    )
    test_size = st.sidebar.slider("Test Split Fraction", 0.10, 0.40, 0.20, 0.05)
    cv_folds = st.sidebar.slider("Cross-Validation Folds", 2, 10, 3)

    user_requirements = {
        "optimization_goal": opt_goal,
        "interpretability_priority": interp_prio,
        "compute_budget": compute_budget,
        "expect_nonlinear": expect_nonlinear,
        "redundancy_reduction_required": redundancy_req,
        "feature_reduction_mandatory": reduction_mandatory,
        "is_time_series": is_time_series,
        "n_features_to_select": k_selected,
        "auto_select_k": False,
        "redundancy_threshold": redundancy_thr,
        "max_execution_time": max_exec_time,
        "cv_folds": cv_folds,
    }

    inf_result, rec_bundle = system.recommend(profile, user_requirements=user_requirements, weights=weights)

    # Selection Execution Control in Sidebar
    st.sidebar.header("4. Run Selection")
    eligible_methods = [r.method_id for r in rec_bundle.ranked_methods]
    if eligible_methods:
        chosen_method = st.sidebar.selectbox(
            "Method to Execute",
            options=eligible_methods,
            format_func=lambda m: f"{METHOD_REGISTRY[m].display_name}",
        )
        if st.sidebar.button("Execute Feature Selection & Evaluation", type="primary"):
            with st.spinner(f"Running leakage-free {METHOD_REGISTRY[chosen_method].display_name}..."):
                try:
                    eval_comp, sel_res = system.run_selection_and_evaluation(
                        df=df,
                        profile=profile,
                        method_id=chosen_method,
                        k=k_selected,
                        test_size=test_size,
                        cv_folds=cv_folds,
                        is_time_series=is_time_series,
                    )
                    st.session_state["last_sel_result"] = sel_res
                    st.session_state["last_eval_comp"] = eval_comp
                except Exception as exc:
                    st.error(f"Selection execution failed: {exc}")

    sel_result = st.session_state.get("last_sel_result")
    eval_comp = st.session_state.get("last_eval_comp")

    # ---------------- MAIN NAVIGATION ----------------
    page = st.radio(
        "Navigation",
        [
            "Dashboard & Rankings",
            "Dataset Explorer",
            "Recommendations & Explainability",
            "Method Comparison",
            "Knowledge Base Explorer",
            "Report Generator",
        ],
        horizontal=True,
    )

    if page == "Dashboard & Rankings":
        render_dashboard(profile, rec_bundle, sel_result, eval_comp)
    elif page == "Dataset Explorer":
        render_dataset_explorer(df, profile)
    elif page == "Recommendations & Explainability":
        render_recommendations(system, profile, inf_result, rec_bundle, user_requirements)
    elif page == "Method Comparison":
        render_comparison(system, df, profile, rec_bundle, k_selected, test_size, cv_folds, is_time_series)
    elif page == "Knowledge Base Explorer":
        render_knowledge_base_explorer(system.kb)
    elif page == "Report Generator":
        render_report_generator(df, profile, inf_result, rec_bundle, sel_result, eval_comp)


if __name__ == "__main__":
    main()
