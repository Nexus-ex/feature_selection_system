"""Dataset Explorer UI view with statistical summaries, correlation heatmap, and PCA diagnostic."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.dataset_analyzer import DatasetProfile
from core.feature_selector import FeatureSelector


def render_dataset_explorer(df: pd.DataFrame, profile: DatasetProfile) -> None:
    """Render dataset preview, column stats, missing analysis, correlation heatmap, and redundancy."""
    st.header("Dataset Explorer")

    t1, t2, t3, t4, t5 = st.tabs(
        ["Preview & Schema", "Missing & Types", "Target Distribution", "Correlation & Redundancy", "Unsupervised PCA Diagnostic"]
    )

    with t1:
        st.subheader("Dataset Preview (First 25 Rows)")
        st.dataframe(df.head(25), use_container_width=True)
        st.subheader("Column Profile")
        st.dataframe(profile.column_summary, use_container_width=True, hide_index=True)
        st.caption(
            f"Approximate Memory Usage: {profile.memory_usage_mb:.3f} MB | "
            f"Duplicate Rows: {profile.n_duplicate_rows} | "
            f"Suggested Targets (requires confirmation): {', '.join(profile.suggested_targets) or 'None detected'}"
        )

    with t2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Feature Type Breakdown")
            type_df = pd.DataFrame(
                {
                    "Type": ["Numerical", "Categorical", "Boolean", "Constant", "Near-Constant"],
                    "Count": [
                        len(profile.numerical_features),
                        len(profile.categorical_features),
                        len(profile.boolean_features),
                        len(profile.constant_features),
                        len(profile.near_constant_features),
                    ],
                }
            )
            st.dataframe(type_df, use_container_width=True, hide_index=True)
        with col_b:
            st.subheader("Missing Values by Column (%)")
            miss_items = [(k, v) for k, v in profile.missing_per_column.items() if v > 0]
            if miss_items:
                miss_df = pd.DataFrame(miss_items, columns=["Column", "Missing (%)"]).sort_values(
                    "Missing (%)", ascending=False
                )
                st.dataframe(miss_df, use_container_width=True, hide_index=True)
            else:
                st.success("No missing values detected in any column.")

    with t3:
        st.subheader(f"Target Analysis ({profile.problem_type.replace('_', ' ').title()})")
        if profile.problem_type == "unsupervised" or not profile.target_column:
            st.info("Unsupervised mode active (no target variable selected).")
        else:
            st.json(profile.target_distribution)
            if profile.problem_type in {"binary_classification", "multiclass_classification"}:
                st.metric("Class Imbalance Ratio (Max / Min)", f"{profile.imbalance_ratio:.2f} : 1")
                dist_df = pd.DataFrame(
                    list(profile.target_distribution.items()), columns=["Class", "Count"]
                )
                fig, ax = plt.subplots(figsize=(6, 3.2))
                ax.bar(dist_df["Class"], dist_df["Count"], color="#2b6cb0")
                ax.set_ylabel("Samples")
                ax.set_title("Target Class Distribution")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            elif profile.problem_type == "regression":
                tcol = profile.target_column[0] if isinstance(profile.target_column, list) else profile.target_column
                vals = pd.to_numeric(df[tcol], errors="coerce").dropna()
                fig, ax = plt.subplots(figsize=(6, 3.2))
                ax.hist(vals, bins=25, color="#2f855a", edgecolor="white")
                ax.set_xlabel(tcol)
                ax.set_ylabel("Frequency")
                ax.set_title(f"Distribution of Target '{tcol}'")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    with t4:
        st.subheader("Numerical Correlation Heatmap")
        if not profile.correlation_matrix.empty:
            corr = profile.correlation_matrix
            limit = min(25, corr.shape[0])
            sub = corr.iloc[:limit, :limit]
            fig, ax = plt.subplots(figsize=(min(10, 0.55 * limit + 2), min(8, 0.45 * limit + 2)))
            im = ax.imshow(sub.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
            ax.set_xticks(range(limit))
            ax.set_yticks(range(limit))
            ax.set_xticklabels(sub.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(sub.index, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title("Pearson Correlation Matrix")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("At least 2 non-constant numerical features are required for a correlation matrix.")

        st.subheader("Redundant Feature Pairs & Groups")
        if profile.redundant_pairs:
            red_df = pd.DataFrame(profile.redundant_pairs, columns=["Feature A", "Feature B", "Pearson r"])
            st.dataframe(red_df, use_container_width=True, hide_index=True)
            st.write("Correlated Feature Groups:", profile.redundant_groups)
        else:
            st.success("No feature pairs exceed the current redundancy threshold.")

    with t5:
        st.subheader("PCA Dimensionality Diagnostic (Not Feature Selection)")
        st.info(
            "Important Distinction: Feature selection retains a subset of original interpretable features. "
            "PCA is a dimensionality-reduction transform that constructs orthogonal linear combinations (principal components) "
            "and is shown here solely as an unsupervised variance diagnostic."
        )
        if profile.feature_columns and st.button("Run PCA Variance Diagnostic"):
            diag = FeatureSelector.pca_diagnostic(df[profile.feature_columns])
            st.metric("Components Needed for 95% Variance", diag["components_for_95pct_variance"])
            st.write("Explained Variance Ratio:", diag["explained_variance_ratio"][:10])
            st.write("Top PC1 Absolute Loadings:", diag["top_pc1_loadings"])
