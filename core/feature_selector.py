"""Leakage-free feature selector orchestrator mapping encoded scores back to original features."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from algorithms.embedded_methods import run_embedded_method
from algorithms.filter_methods import SelectionOutput, _build_ranking_df, run_filter_method
from algorithms.registry import get_method_spec
from algorithms.unsupervised_methods import run_pca_diagnostic, run_unsupervised_method
from algorithms.wrapper_methods import run_wrapper_method
from core.preprocessing import LeakageSafePreprocessor
from core.validation import DatasetValidator, ValidationError


@dataclass
class FeatureSelectionRunResult:
    """End-to-end result of running a feature-selection method on training data."""

    method_id: str
    method_name: str
    category: str
    selected_features: List[str]
    rejected_features: List[str]
    original_feature_scores: Dict[str, float]
    ranking_table: pd.DataFrame
    n_original_features: int
    n_selected_features: int
    reduction_pct: float
    runtime_seconds: float
    preprocessor: LeakageSafePreprocessor
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class FeatureSelector:
    """
    Executes feature selection strictly on training data (X_train, y_train) so test data never leaks.
    Aggregates one-hot encoded scores back to original feature columns so selected_features
    always exist in the original dataset and never include the target.
    """

    def select_on_train(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[Union[pd.Series, pd.DataFrame, np.ndarray]],
        method_id: str,
        problem_type: str,
        k: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ) -> FeatureSelectionRunResult:
        """Fit preprocessing and feature selector strictly on training split."""
        spec = get_method_spec(method_id)
        if spec is None:
            raise ValidationError(f"Unknown feature-selection method: '{method_id}'.")

        if X_train.empty or X_train.shape[1] == 0:
            raise ValidationError("Training feature matrix is empty.")

        original_cols = list(X_train.columns)
        k_valid, k_warn = DatasetValidator.validate_k(k, len(original_cols))
        warnings: List[str] = [k_warn] if k_warn else []

        # Determine appropriate scaling for the selected method
        if spec.requires_non_negative:
            scaling = "none"
        elif spec.requires_scaling:
            scaling = "standard"
        else:
            scaling = "none"

        t0 = time.perf_counter()
        preprocessor = LeakageSafePreprocessor(scaling=scaling)
        X_enc = preprocessor.fit_transform(X_train)
        assert preprocessor.state_ is not None
        enc_names = preprocessor.state_.encoded_feature_names
        enc_to_orig = preprocessor.state_.encoded_to_original

        if X_enc.shape[1] == 0:
            raise ValidationError("Preprocessing produced 0 usable feature columns.")

        # Select in encoded space (k_enc scaled appropriately if one-hot expanded)
        k_enc = min(X_enc.shape[1], max(k_valid, int(np.ceil(k_valid * (X_enc.shape[1] / max(1, len(original_cols)))))))
        y_arr = None if y_train is None else np.asarray(y_train)

        if spec.category == "filter":
            out: SelectionOutput = run_filter_method(
                method_id, X_enc, y_arr, enc_names, problem_type, k=k_enc, params=params, random_state=random_state
            )
        elif spec.category == "wrapper":
            out = run_wrapper_method(
                method_id, X_enc, y_arr, enc_names, problem_type, k=k_enc, params=params, random_state=random_state
            )
        elif spec.category == "embedded":
            out = run_embedded_method(
                method_id, X_enc, y_arr, enc_names, problem_type, k=k_enc, params=params, random_state=random_state
            )
        elif spec.category == "unsupervised":
            out = run_unsupervised_method(
                method_id, X_enc, enc_names, k=k_enc, params=params, random_state=random_state
            )
        else:
            raise ValidationError(f"Unsupported method category: '{spec.category}'.")

        warnings.extend(out.warnings)

        # Aggregate encoded scores back to original columns (max score across one-hot levels)
        orig_scores: Dict[str, float] = {c: 0.0 for c in original_cols}
        orig_counts: Dict[str, int] = {c: 0 for c in original_cols}
        for ename, sc in out.scores.items():
            orig = enc_to_orig.get(ename, ename)
            if orig in orig_scores:
                if orig_counts[orig] == 0:
                    orig_scores[orig] = float(sc)
                else:
                    orig_scores[orig] = max(orig_scores[orig], float(sc))
                orig_counts[orig] += 1

        # Map selected encoded features back to original features while respecting k_valid
        mapped_selected: List[str] = []
        for ename in out.selected_features:
            orig = enc_to_orig.get(ename, ename)
            if orig in orig_scores and orig not in mapped_selected:
                mapped_selected.append(orig)

        # For fixed-k methods, enforce exact k_valid unless method is adaptive (rfecv/variance_threshold/correlation_redundancy_filter)
        adaptive_methods = {"rfecv", "variance_threshold", "correlation_redundancy_filter"}
        if method_id not in adaptive_methods:
            if len(mapped_selected) > k_valid:
                mapped_selected = sorted(mapped_selected, key=lambda c: (-orig_scores[c], c))[:k_valid]
            elif len(mapped_selected) < k_valid:
                remaining = sorted(
                    [c for c in original_cols if c not in mapped_selected],
                    key=lambda c: (-orig_scores[c], c),
                )
                mapped_selected.extend(remaining[: k_valid - len(mapped_selected)])
        elif len(mapped_selected) == 0:
            warnings.append("Adaptive selector returned 0 features; falling back to top-1 feature.")
            best_c = max(original_cols, key=lambda c: (orig_scores[c], c))
            mapped_selected = [best_c]

        rejected = [c for c in original_cols if c not in set(mapped_selected)]
        score_vec = np.array([orig_scores[c] for c in original_cols], dtype=float)
        ranking_df = _build_ranking_df(
            original_cols,
            score_vec,
            set(mapped_selected),
            f"Selected by {spec.display_name}",
            f"Rejected by {spec.display_name}",
        )

        runtime = time.perf_counter() - t0
        n_orig = len(original_cols)
        n_sel = len(mapped_selected)
        red_pct = ((n_orig - n_sel) / max(1, n_orig)) * 100.0

        return FeatureSelectionRunResult(
            method_id=method_id,
            method_name=spec.display_name,
            category=spec.category,
            selected_features=mapped_selected,
            rejected_features=rejected,
            original_feature_scores=orig_scores,
            ranking_table=ranking_df,
            n_original_features=n_orig,
            n_selected_features=n_sel,
            reduction_pct=round(red_pct, 2),
            runtime_seconds=round(runtime, 4),
            preprocessor=preprocessor,
            warnings=warnings,
            metadata=out.metadata,
        )

    @staticmethod
    def pca_diagnostic(X_train: pd.DataFrame, n_components: Optional[int] = None) -> Dict[str, Any]:
        """Run PCA dimensionality analysis strictly on X_train (kept distinct from feature selection)."""
        prep = LeakageSafePreprocessor(scaling="standard")
        X_enc = prep.fit_transform(X_train)
        assert prep.state_ is not None
        return run_pca_diagnostic(X_enc, prep.state_.encoded_feature_names, n_components=n_components)
