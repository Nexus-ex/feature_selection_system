"""Unsupervised feature selection methods and separate PCA dimensionality diagnostic."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from algorithms.filter_methods import SelectionOutput, _build_ranking_df, _sanitize_scores, run_filter_method


def run_unsupervised_method(
    method_id: str,
    X: np.ndarray,
    feature_names: List[str],
    k: int,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> SelectionOutput:
    """Execute unsupervised feature selection (preserves original features)."""
    cfg = params or {}
    n_samples, n_features = X.shape
    k = max(1, min(k, n_features))
    warnings: List[str] = []

    if method_id == "variance_threshold":
        return run_filter_method(
            "variance_threshold", X, None, feature_names, "unsupervised", k, cfg, random_state
        )

    if method_id == "correlation_redundancy_filter":
        threshold = float(cfg.get("threshold", 0.85))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        if corr.ndim == 0:
            corr = np.array([[1.0]])

        variances = np.var(X, axis=0)
        order = sorted(range(n_features), key=lambda i: (-variances[i], feature_names[i]))
        selected_idx: List[int] = []
        dropped_by: Dict[int, str] = {}
        for idx in order:
            if any(corr[idx, s] >= threshold for s in selected_idx):
                partner = next(feature_names[s] for s in selected_idx if corr[idx, s] >= threshold)
                dropped_by[idx] = partner
                continue
            selected_idx.append(idx)
            if len(selected_idx) >= k and cfg.get("enforce_k", False):
                break
        mean_corr = np.array(
            [float(np.mean(np.delete(corr[i], i))) if n_features > 1 else 0.0 for i in range(n_features)]
        )
        scores, w = _sanitize_scores(1.0 - mean_corr, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in selected_idx]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Retained (max |r| < {threshold} with selected set)",
            f"Removed as redundant (|r| >= {threshold})",
        )
        return SelectionOutput(
            method_id, selected, dict(zip(feature_names, scores.tolist())), rankings,
            {"redundancy_threshold": threshold, "dropped_pairs": {feature_names[i]: p for i, p in dropped_by.items()}},
            warnings,
        )

    if method_id == "feature_clustering":
        if n_features <= 1:
            scores = np.ones(n_features, dtype=float)
            rankings = _build_ranking_df(feature_names, scores, set(feature_names), "Single feature retained", "")
            return SelectionOutput(method_id, list(feature_names), dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.clip(np.nan_to_num(corr, nan=0.0), 0.0, 1.0)
        dist = 1.0 - corr
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        Z = linkage(condensed, method="average")
        n_clusters = max(1, min(k, n_features))
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")

        selected_idx = []
        scores = np.zeros(n_features, dtype=float)
        cluster_map: Dict[int, List[str]] = {}
        for cid in sorted(np.unique(labels)):
            members = np.where(labels == cid)[0]
            cluster_map[int(cid)] = [feature_names[m] for m in members]
            # Pick medoid: member with highest mean correlation to its own cluster
            if len(members) == 1:
                medoid = int(members[0])
                scores[medoid] = 1.0
            else:
                sub = corr[np.ix_(members, members)]
                avg_sim = sub.mean(axis=1)
                best_pos = int(np.argmax(avg_sim))
                medoid = int(members[best_pos])
                for pos, m in enumerate(members):
                    scores[m] = float(avg_sim[pos])
            selected_idx.append(medoid)

        scores, w = _sanitize_scores(scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in selected_idx]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            "Cluster medoid representative feature", "Redundant cluster member",
        )
        return SelectionOutput(
            method_id, selected, dict(zip(feature_names, scores.tolist())), rankings,
            {"n_clusters": len(cluster_map), "clusters": cluster_map}, warnings,
        )

    if method_id == "unsupervised_relevance":
        # Combines normalized robust dispersion (MAD) with non-redundancy (1 - mean |r|)
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0)
        mad_norm = mad / max(float(np.max(mad)), 1e-12)
        if n_features > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.abs(np.corrcoef(X, rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            uniqueness = np.array([1.0 - float(np.mean(np.delete(corr[i], i))) for i in range(n_features)])
        else:
            uniqueness = np.ones(n_features, dtype=float)
        raw = 0.5 * mad_norm + 0.5 * np.clip(uniqueness, 0.0, 1.0)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Top-{k} unsupervised dispersion & uniqueness", "Lower unsupervised relevance",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    raise ValueError(f"Unsupported unsupervised feature-selection method: '{method_id}'.")


def run_pca_diagnostic(X: np.ndarray, feature_names: List[str], n_components: Optional[int] = None) -> Dict[str, Any]:
    """
    PCA Dimensionality Reduction Diagnostic (NOT Feature Selection).
    Explicitly separated because PCA creates transformed linear combinations rather than preserving original features.
    """
    n_samples, n_features = X.shape
    Xc = X - X.mean(axis=0)
    stds = Xc.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    Xs = Xc / stds
    _, s, vt = np.linalg.svd(Xs, full_matrices=False)
    ev = (s ** 2) / max(1, n_samples - 1)
    total = float(np.sum(ev))
    evr = ev / max(total, 1e-12)
    cum = np.cumsum(evr)
    n_comp = min(n_components or min(n_samples, n_features), len(evr))
    n_95 = int(np.searchsorted(cum, 0.95) + 1) if len(cum) > 0 else 0
    return {
        "is_feature_selection": False,
        "category": "dimensionality_reduction",
        "note": "PCA is a dimensionality-reduction transform that constructs orthogonal linear combinations (principal components); it does NOT select original features.",
        "explained_variance_ratio": [round(float(v), 5) for v in evr[:n_comp]],
        "cumulative_variance_ratio": [round(float(v), 5) for v in cum[:n_comp]],
        "components_for_95pct_variance": min(n_95, len(evr)),
        "top_pc1_loadings": dict(
            sorted(
                [(feature_names[i], round(float(abs(vt[0, i])), 4)) for i in range(n_features)],
                key=lambda x: -x[1],
            )[: min(10, n_features)]
        ) if len(vt) > 0 else {},
    }
