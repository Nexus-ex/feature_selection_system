"""All 12 Filter Feature Selection methods with sklearn-primary + NumPy/SciPy fallback."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


@dataclass
class SelectionOutput:
    """Standardized result returned by every feature-selection algorithm."""

    method_id: str
    selected_features: List[str]
    scores: Dict[str, float]
    rankings: pd.DataFrame
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _sanitize_scores(raw_scores: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Replace NaN/Inf scores safely with 0.0 and emit warnings if found."""
    warnings: List[str] = []
    arr = np.asarray(raw_scores, dtype=float).copy()
    bad_mask = ~np.isfinite(arr)
    if bad_mask.any():
        bad_cols = [feature_names[i] for i in np.where(bad_mask)[0][:5]]
        warnings.append(
            f"Non-finite feature scores (NaN/Inf) replaced with 0.0 for: {', '.join(bad_cols)}."
        )
        arr[bad_mask] = 0.0
    return arr, warnings


def _build_ranking_df(
    feature_names: List[str],
    scores: np.ndarray,
    selected_set: set,
    reason_selected: str,
    reason_rejected: str,
) -> pd.DataFrame:
    """Create deterministic feature ranking DataFrame (tie-broken by feature name)."""
    order = sorted(range(len(feature_names)), key=lambda i: (-float(scores[i]), feature_names[i]))
    rows = []
    for rank, idx in enumerate(order, start=1):
        fname = feature_names[idx]
        is_sel = fname in selected_set
        rows.append(
            {
                "Rank": rank,
                "Feature": fname,
                "Score": round(float(scores[idx]), 6),
                "Status": "Selected" if is_sel else "Rejected",
                "Reason": reason_selected if is_sel else reason_rejected,
            }
        )
    return pd.DataFrame(rows)


def _encode_target_1d(y: np.ndarray, problem_type: str) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim == 2:
        arr = arr[:, 0]
    if problem_type == "regression":
        return arr.astype(float)
    _, inv = np.unique(arr.astype(str), return_inverse=True)
    return inv


def _histogram_mi(x: np.ndarray, y: np.ndarray, is_classification: bool, n_bins: int = 10) -> float:
    """Compute discrete/binned mutual information MI(X,Y) = Sum p(x,y) log(p(x,y)/(p(x)p(y)))."""
    if np.std(x) == 0:
        return 0.0
    x_unique = np.unique(x)
    if len(x_unique) <= n_bins:
        _, x_disc = np.unique(x, return_inverse=True)
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(x, quantiles))
        if len(edges) <= 2:
            x_disc = np.zeros_like(x, dtype=int)
        else:
            x_disc = np.digitize(x, edges[1:-1], right=False)

    if is_classification:
        _, y_disc = np.unique(y, return_inverse=True)
    else:
        if np.std(y) == 0:
            return 0.0
        edges_y = np.unique(np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges_y) <= 2:
            return 0.0
        y_disc = np.digitize(y, edges_y[1:-1], right=False)

    n = len(x_disc)
    if n == 0:
        return 0.0
    nx = int(x_disc.max()) + 1
    ny = int(y_disc.max()) + 1
    joint = np.zeros((nx, ny), dtype=float)
    np.add.at(joint, (x_disc, y_disc), 1.0)
    pxy = joint / n
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))
    return max(0.0, mi)


def _anova_f_numpy(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    n_samples, n_features = X.shape
    k_classes = len(classes)
    if k_classes < 2 or n_samples <= k_classes:
        return np.zeros(n_features, dtype=float)
    overall_mean = X.mean(axis=0)
    ss_between = np.zeros(n_features, dtype=float)
    ss_within = np.zeros(n_features, dtype=float)
    for c in classes:
        Xc = X[y == c]
        nc = Xc.shape[0]
        if nc == 0:
            continue
        mc = Xc.mean(axis=0)
        ss_between += nc * (mc - overall_mean) ** 2
        ss_within += ((Xc - mc) ** 2).sum(axis=0)
    ms_between = ss_between / max(1, k_classes - 1)
    ms_within = ss_within / max(1, n_samples - k_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_vals = np.where(ms_within > 1e-12, ms_between / ms_within, 0.0)
    return f_vals


def _f_regression_numpy(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    y_c = y - y.mean()
    y_norm = np.linalg.norm(y_c)
    if y_norm == 0 or n <= 2:
        return np.zeros(X.shape[1], dtype=float)
    X_c = X - X.mean(axis=0)
    X_norm = np.linalg.norm(X_c, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(X_norm > 1e-12, (X_c.T @ y_c) / (X_norm * y_norm), 0.0)
    r2 = np.clip(r ** 2, 0.0, 1.0 - 1e-12)
    return (r2 / (1.0 - r2)) * (n - 2)


def _chi2_numpy(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if (X < 0).any():
        raise ValueError("Chi-Square test requires non-negative feature values.")
    classes = np.unique(y)
    Y = np.zeros((len(y), len(classes)), dtype=float)
    for idx, c in enumerate(classes):
        Y[y == c, idx] = 1.0
    observed = Y.T @ X  # (n_classes, n_features)
    feature_count = X.sum(axis=0, keepdims=True)
    class_prob = Y.mean(axis=0, keepdims=True).T
    expected = class_prob @ feature_count
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 1e-12, ((observed - expected) ** 2) / expected, 0.0)
    return terms.sum(axis=0)


def _fisher_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    n_features = X.shape[1]
    if len(classes) < 2:
        return np.zeros(n_features, dtype=float)
    mu = X.mean(axis=0)
    num = np.zeros(n_features, dtype=float)
    den = np.zeros(n_features, dtype=float)
    for c in classes:
        Xc = X[y == c]
        nc = Xc.shape[0]
        if nc == 0:
            continue
        mc = Xc.mean(axis=0)
        vc = Xc.var(axis=0)
        num += nc * (mc - mu) ** 2
        den += nc * vc
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-12, num / den, 0.0)


def _relieff(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    n_neighbors: int = 10,
    max_samples: int = 400,
    random_state: int = 42,
) -> np.ndarray:
    """ReliefF (classification) and RReliefF-style (regression) instance-based filter."""
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    mins = X.min(axis=0)
    ranges = X.max(axis=0) - mins
    ranges = np.where(ranges > 1e-12, ranges, 1.0)
    Xn = (X - mins) / ranges

    m = min(n_samples, max_samples)
    sample_idx = rng.choice(n_samples, size=m, replace=False) if m < n_samples else np.arange(n_samples)
    weights = np.zeros(n_features, dtype=float)
    k = max(1, min(n_neighbors, n_samples - 1))

    if problem_type == "regression":
        y_range = float(np.max(y) - np.min(y))
        if y_range <= 1e-12:
            return weights
        for idx in sample_idx:
            dists = np.sum(np.abs(Xn - Xn[idx]), axis=1)
            dists[idx] = np.inf
            nn = np.argpartition(dists, k)[:k]
            dy = np.abs(y[nn] - y[idx]) / y_range
            dx = np.abs(Xn[nn] - Xn[idx])
            # Features that change when y changes get positive weight; features that change when y is similar get penalized
            weights += np.mean((dy[:, None] - 0.5) * dx, axis=0) / m
        return weights

    classes, counts = np.unique(y, return_counts=True)
    priors = {c: cnt / n_samples for c, cnt in zip(classes, counts)}
    for idx in sample_idx:
        yi = y[idx]
        dists = np.sum(np.abs(Xn - Xn[idx]), axis=1)
        dists[idx] = np.inf

        same_mask = y == yi
        same_mask[idx] = False
        same_idx = np.where(same_mask)[0]
        if len(same_idx) > 0:
            kh = min(k, len(same_idx))
            hit_nn = same_idx[np.argpartition(dists[same_idx], kh - 1)[:kh]]
            weights -= np.mean(np.abs(Xn[hit_nn] - Xn[idx]), axis=0) / m

        denom = max(1e-12, 1.0 - priors[yi])
        for c in classes:
            if c == yi:
                continue
            other_idx = np.where(y == c)[0]
            if len(other_idx) == 0:
                continue
            km = min(k, len(other_idx))
            miss_nn = other_idx[np.argpartition(dists[other_idx], km - 1)[:km]]
            weights += (priors[c] / denom) * np.mean(np.abs(Xn[miss_nn] - Xn[idx]), axis=0) / m
    return weights


def _cfs_select(X: np.ndarray, y: np.ndarray, k: int, problem_type: str) -> Tuple[List[int], np.ndarray]:
    """Hall's Correlation-Based Feature Selection (greedy forward merit maximization)."""
    n_features = X.shape[1]
    y_num = y.astype(float)
    # Relevance r_cf
    r_cf = np.zeros(n_features, dtype=float)
    for j in range(n_features):
        if np.std(X[:, j]) > 1e-12 and np.std(y_num) > 1e-12:
            r_cf[j] = abs(float(np.corrcoef(X[:, j], y_num)[0, 1]))
    # Pairwise correlation r_ff
    with np.errstate(divide="ignore", invalid="ignore"):
        r_ff = np.abs(np.corrcoef(X, rowvar=False))
    r_ff = np.nan_to_num(r_ff, nan=0.0)
    if r_ff.ndim == 0:
        r_ff = np.array([[1.0]])

    selected: List[int] = []
    remaining = list(range(n_features))
    scores = np.zeros(n_features, dtype=float)

    while len(selected) < k and remaining:
        best_j = None
        best_merit = -np.inf
        for j in remaining:
            cand = selected + [j]
            m = len(cand)
            mean_rcf = float(np.mean(r_cf[cand]))
            if m == 1:
                merit = mean_rcf
            else:
                sub = r_ff[np.ix_(cand, cand)]
                mean_rff = float((np.sum(sub) - m) / (m * (m - 1)))
                merit = (m * mean_rcf) / np.sqrt(m + m * (m - 1) * mean_rff + 1e-12)
            if merit > best_merit:
                best_merit = merit
                best_j = j
        assert best_j is not None
        selected.append(best_j)
        remaining.remove(best_j)
        scores[best_j] = max(0.0, best_merit) + (k - len(selected) + 1) * 1e-4

    # Assign base relevance to unselected features for ranking completeness
    for j in remaining:
        scores[j] = r_cf[j] * 0.5
    return selected, scores


def _mrmr_select(
    X: np.ndarray, y: np.ndarray, k: int, problem_type: str, random_state: int = 42
) -> Tuple[List[int], np.ndarray]:
    """Minimum Redundancy Maximum Relevance (mRMR) greedy selection."""
    n_features = X.shape[1]
    is_clf = problem_type != "regression"
    rel = np.array(
        [_histogram_mi(X[:, j], y, is_classification=is_clf) for j in range(n_features)],
        dtype=float,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    if corr.ndim == 0:
        corr = np.array([[1.0]])

    selected: List[int] = []
    remaining = list(range(n_features))
    scores = np.zeros(n_features, dtype=float)

    first = int(np.argmax(rel))
    selected.append(first)
    remaining.remove(first)
    scores[first] = rel[first]

    while len(selected) < k and remaining:
        best_j = None
        best_val = -np.inf
        for j in remaining:
            red = float(np.mean(corr[j, selected]))
            val = rel[j] - red
            if val > best_val:
                best_val = val
                best_j = j
        assert best_j is not None
        selected.append(best_j)
        remaining.remove(best_j)
        scores[best_j] = best_val

    for j in remaining:
        red = float(np.mean(corr[j, selected])) if selected else 0.0
        scores[j] = rel[j] - red

    # Shift scores slightly if needed so selected features rank cleanly above unselected
    return selected, scores


def run_filter_method(
    method_id: str,
    X: np.ndarray,
    y: Optional[np.ndarray],
    feature_names: List[str],
    problem_type: str,
    k: int,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> SelectionOutput:
    """Execute one of the 12 filter feature-selection methods on preprocessed numeric matrix X."""
    cfg = params or {}
    n_samples, n_features = X.shape
    k = max(1, min(k, n_features))
    warnings: List[str] = []

    if method_id == "variance_threshold":
        threshold = float(cfg.get("threshold", 0.0))
        variances = np.var(X, axis=0)
        scores, w = _sanitize_scores(variances, feature_names)
        warnings.extend(w)
        passed = [feature_names[i] for i in range(n_features) if scores[i] > threshold]
        if not passed:
            warnings.append(
                f"No features exceeded variance threshold {threshold}; keeping top-{k} highest-variance features as fallback."
            )
            order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
            selected = [feature_names[i] for i in order[:k]]
        else:
            # If user also asked for top k, take top k among those passing threshold
            passed_sorted = sorted(passed, key=lambda f: (-scores[feature_names.index(f)], f))
            selected = passed_sorted[:k] if cfg.get("enforce_k", False) else passed_sorted
        rankings = _build_ranking_df(
            feature_names,
            scores,
            set(selected),
            f"Variance > {threshold}",
            f"Variance <= {threshold} or below top-k cutoff",
        )
        return SelectionOutput(
            method_id=method_id,
            selected_features=selected,
            scores={f: float(s) for f, s in zip(feature_names, scores)},
            rankings=rankings,
            metadata={"threshold": threshold, "scale_sensitive": True},
            warnings=warnings,
        )

    if y is None or problem_type == "unsupervised":
        raise ValueError(f"Filter method '{method_id}' requires a supervised target variable.")

    y_1d = _encode_target_1d(y, problem_type)

    if method_id == "pearson_correlation":
        if problem_type != "regression":
            raise ValueError("Pearson Correlation requires a continuous regression target.")
        raw = np.zeros(n_features, dtype=float)
        for j in range(n_features):
            if np.std(X[:, j]) > 1e-12 and np.std(y_1d) > 1e-12:
                raw[j] = abs(float(np.corrcoef(X[:, j], y_1d)[0, 1]))
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} |Pearson r|", "Below top-k |Pearson r|"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "spearman_correlation":
        if problem_type != "regression":
            raise ValueError("Spearman Correlation requires a continuous regression target.")
        raw = np.zeros(n_features, dtype=float)
        for j in range(n_features):
            if np.std(X[:, j]) > 1e-12 and np.std(y_1d) > 1e-12:
                rho, _ = stats.spearmanr(X[:, j], y_1d)
                raw[j] = abs(float(rho)) if np.isfinite(rho) else 0.0
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} |Spearman rho|", "Below top-k |Spearman rho|"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "chi_square":
        if problem_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError("Chi-Square Test requires a categorical classification target.")
        if (X < 0).any():
            raise ValueError("Chi-Square Test requires non-negative feature values; negative values detected.")
        if HAS_SKLEARN:
            from sklearn.feature_selection import chi2
            raw, _ = chi2(X, y_1d)
        else:
            raw = _chi2_numpy(X, y_1d)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} Chi-Square statistic", "Below top-k Chi-Square cutoff"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "anova_f_test":
        if problem_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError("ANOVA F-Test requires a classification target.")
        if HAS_SKLEARN:
            from sklearn.feature_selection import f_classif
            raw, _ = f_classif(X, y_1d)
        else:
            raw = _anova_f_numpy(X, y_1d)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} ANOVA F-statistic", "Below top-k ANOVA F cutoff"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "univariate_f_test":
        if problem_type == "regression":
            if HAS_SKLEARN:
                from sklearn.feature_selection import f_regression
                raw, _ = f_regression(X, y_1d)
            else:
                raw = _f_regression_numpy(X, y_1d)
        else:
            if HAS_SKLEARN:
                from sklearn.feature_selection import f_classif
                raw, _ = f_classif(X, y_1d)
            else:
                raw = _anova_f_numpy(X, y_1d)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} Univariate F-test", "Below top-k Univariate F cutoff"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "mutual_information":
        if problem_type == "multilabel_classification" and np.asarray(y).ndim == 2:
            Y2 = np.asarray(y)
            raw = np.mean(
                [
                    np.array([_histogram_mi(X[:, j], Y2[:, c], True) for j in range(n_features)])
                    for c in range(Y2.shape[1])
                ],
                axis=0,
            )
        elif HAS_SKLEARN:
            if problem_type == "regression":
                from sklearn.feature_selection import mutual_info_regression
                raw = mutual_info_regression(X, y_1d, n_neighbors=min(3, max(1, n_samples - 1)), random_state=random_state)
            else:
                from sklearn.feature_selection import mutual_info_classif
                raw = mutual_info_classif(X, y_1d, n_neighbors=min(3, max(1, n_samples - 1)), random_state=random_state)
        else:
            is_clf = problem_type != "regression"
            raw = np.array([_histogram_mi(X[:, j], y_1d, is_classification=is_clf) for j in range(n_features)])
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} Mutual Information", "Below top-k Mutual Information"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "information_gain":
        if problem_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError("Information Gain requires a categorical classification target.")
        n_bins = int(cfg.get("n_bins", 10))
        raw = np.array([_histogram_mi(X[:, j], y_1d, is_classification=True, n_bins=n_bins) for j in range(n_features)])
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} Information Gain (nats)", "Below top-k Information Gain"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "fisher_score":
        if problem_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError("Fisher Score requires a classification target.")
        raw = _fisher_score(X, y_1d)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} Fisher Score", "Below top-k Fisher Score"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "relieff":
        raw = _relieff(
            X,
            y_1d,
            problem_type=problem_type,
            n_neighbors=int(cfg.get("n_neighbors", 10)),
            max_samples=int(cfg.get("max_samples", 400)),
            random_state=random_state,
        )
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), f"Top-{k} ReliefF weight", "Below top-k ReliefF weight"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "cfs":
        sel_idx, raw = _cfs_select(X, y_1d, k=k, problem_type=problem_type)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in sel_idx]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), "Selected by CFS merit heuristic", "Pruned due to lower merit / redundancy"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    if method_id == "mrmr":
        sel_idx, raw = _mrmr_select(X, y_1d, k=k, problem_type=problem_type, random_state=random_state)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in sel_idx]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected), "Selected by mRMR (max relevance - min redundancy)", "Pruned by mRMR redundancy penalty"
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {}, warnings)

    raise ValueError(f"Unsupported filter method: '{method_id}'.")
