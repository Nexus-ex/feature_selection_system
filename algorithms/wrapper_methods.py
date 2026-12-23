"""All 7 Wrapper Feature Selection methods with strict computational safeguards."""

from __future__ import annotations

import importlib.util
import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from algorithms.filter_methods import SelectionOutput, _build_ranking_df, _encode_target_1d, _sanitize_scores

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class _FastRidgeFallback:
    """Deterministic closed-form L2 linear regressor/classifier fallback when sklearn is absent."""

    def __init__(self, problem_type: str, alpha: float = 1.0) -> None:
        self.problem_type = problem_type
        self.alpha = alpha
        self.coef_: np.ndarray = np.array([])
        self.intercept_: float = 0.0
        self.classes_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FastRidgeFallback":
        n, p = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        reg = np.eye(p + 1) * self.alpha
        reg[-1, -1] = 0.0
        if self.problem_type == "regression":
            w = np.linalg.lstsq(Xb.T @ Xb + reg, Xb.T @ y.astype(float), rcond=None)[0]
            self.coef_ = w[:-1]
            self.intercept_ = float(w[-1])
        else:
            self.classes_ = np.unique(y)
            if len(self.classes_) <= 2:
                y_bin = (y == self.classes_[-1]).astype(float)
                w = np.linalg.lstsq(Xb.T @ Xb + reg, Xb.T @ y_bin, rcond=None)[0]
                self.coef_ = w[:-1]
                self.intercept_ = float(w[-1])
            else:
                Y = np.zeros((n, len(self.classes_)), dtype=float)
                for idx, c in enumerate(self.classes_):
                    Y[y == c, idx] = 1.0
                W = np.linalg.lstsq(Xb.T @ Xb + reg, Xb.T @ Y, rcond=None)[0]
                self.coef_ = W[:-1, :].T  # (n_classes, n_features)
                self.intercept_ = W[-1, :]
        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        if self.problem_type == "regression":
            preds = X @ self.coef_ + self.intercept_
            ss_res = float(np.sum((y - preds) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            return 1.0 - ss_res / max(ss_tot, 1e-12)
        if len(self.classes_) <= 2:
            raw = X @ self.coef_ + self.intercept_
            preds = np.where(raw >= 0.5, self.classes_[-1], self.classes_[0])
        else:
            raw = X @ self.coef_.T + self.intercept_
            preds = self.classes_[np.argmax(raw, axis=1)]
        return float(np.mean(preds == y))

    def importance(self) -> np.ndarray:
        c = np.asarray(self.coef_, dtype=float)
        return np.mean(np.abs(c), axis=0) if c.ndim == 2 else np.abs(c)


def _cv_splits(n_samples: int, y: np.ndarray, problem_type: str, n_splits: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic fold indices (stratified for classification)."""
    n_splits = max(2, min(n_splits, n_samples))
    if problem_type != "regression":
        classes, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min()) if len(counts) > 0 else 0
        if min_count < 2:
            # Fallback to simple contiguous split
            idx = np.arange(n_samples)
            folds = np.array_split(idx, min(2, n_samples))
            return [(np.concatenate([folds[j] for j in range(len(folds)) if j != i]), folds[i]) for i in range(len(folds))]
        n_splits = min(n_splits, min_count)
        fold_buckets: List[List[int]] = [[] for _ in range(n_splits)]
        for c in classes:
            c_idx = np.where(y == c)[0]
            for pos, sample_i in enumerate(c_idx):
                fold_buckets[pos % n_splits].append(int(sample_i))
        splits = []
        for i in range(n_splits):
            val = np.array(fold_buckets[i], dtype=int)
            tr = np.array([x for j in range(n_splits) if j != i for x in fold_buckets[j]], dtype=int)
            if len(tr) > 0 and len(val) > 0:
                splits.append((tr, val))
        return splits

    idx = np.arange(n_samples)
    folds = np.array_split(idx, n_splits)
    return [
        (np.concatenate([folds[j] for j in range(n_splits) if j != i]), folds[i])
        for i in range(n_splits)
    ]


def _make_base_estimator(problem_type: str, random_state: int = 42) -> Any:
    if HAS_SKLEARN:
        if problem_type == "regression":
            from sklearn.linear_model import Ridge
            return Ridge(alpha=1.0, random_state=random_state)
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=500, random_state=random_state)
    return _FastRidgeFallback(problem_type=problem_type, alpha=1.0)


def _eval_subset_cv(
    X: np.ndarray, y: np.ndarray, subset: List[int], problem_type: str, cv: int, random_state: int
) -> float:
    splits = _cv_splits(X.shape[0], y, problem_type, n_splits=cv)
    scores = []
    X_sub = X[:, subset]
    for tr, va in splits:
        if problem_type != "regression" and len(np.unique(y[tr])) < 2:
            continue
        est = _make_base_estimator(problem_type, random_state=random_state)
        est.fit(X_sub[tr], y[tr])
        scores.append(float(est.score(X_sub[va], y[va])))
    return float(np.mean(scores)) if scores else 0.0


def _estimator_importance(est: Any) -> np.ndarray:
    if hasattr(est, "importance"):
        return est.importance()
    if hasattr(est, "coef_"):
        c = np.asarray(est.coef_, dtype=float)
        return np.mean(np.abs(c), axis=0) if c.ndim == 2 else np.abs(c)
    if hasattr(est, "feature_importances_"):
        return np.asarray(est.feature_importances_, dtype=float)
    raise ValueError("Estimator does not expose coef_ or feature_importances_.")


def run_wrapper_method(
    method_id: str,
    X: np.ndarray,
    y: Optional[np.ndarray],
    feature_names: List[str],
    problem_type: str,
    k: int,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> SelectionOutput:
    """Execute one of the 7 wrapper feature-selection methods on training data X, y."""
    if y is None or problem_type == "unsupervised":
        raise ValueError(f"Wrapper method '{method_id}' requires a supervised target variable.")

    cfg = params or {}
    n_samples, n_features = X.shape
    k = max(1, min(k, n_features))
    cv = int(cfg.get("cv", 3))
    y_1d = _encode_target_1d(y, problem_type)
    warnings: List[str] = []

    if method_id == "exhaustive_selection":
        max_allowed = int(cfg.get("max_features_allowed", 12))
        if n_features > max_allowed:
            raise ValueError(
                f"Exhaustive Feature Selection is blocked for {n_features} features (maximum allowed: {max_allowed}) to prevent O(2^p) combinatorial explosion."
            )
        best_subset: List[int] = [0]
        best_score = -np.inf
        feature_best_scores = np.full(n_features, -np.inf, dtype=float)
        subsets_evaluated = 0
        for size in range(1, min(k, n_features) + 1):
            for comb in itertools.combinations(range(n_features), size):
                comb_list = list(comb)
                sc = _eval_subset_cv(X, y_1d, comb_list, problem_type, cv, random_state)
                subsets_evaluated += 1
                for j in comb_list:
                    if sc > feature_best_scores[j]:
                        feature_best_scores[j] = sc
                if sc > best_score:
                    best_score = sc
                    best_subset = comb_list
        scores, w = _sanitize_scores(feature_best_scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in best_subset]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Member of globally optimal CV subset (CV={best_score:.4f})",
            "Not in globally optimal CV subset",
        )
        return SelectionOutput(
            method_id, selected, dict(zip(feature_names, scores.tolist())), rankings,
            {"best_cv_score": round(best_score, 6), "subsets_evaluated": subsets_evaluated}, warnings,
        )

    if method_id in {"forward_selection", "sfs"}:
        selected_idx: List[int] = []
        remaining = list(range(n_features))
        scores = np.zeros(n_features, dtype=float)
        step_history: List[Dict[str, Any]] = []
        while len(selected_idx) < k and remaining:
            best_j = remaining[0]
            best_sc = -np.inf
            for j in remaining:
                sc = _eval_subset_cv(X, y_1d, selected_idx + [j], problem_type, cv, random_state)
                if sc > best_sc:
                    best_sc = sc
                    best_j = j
            selected_idx.append(best_j)
            remaining.remove(best_j)
            scores[best_j] = max(0.0, best_sc) + (k - len(selected_idx) + 1) * 1e-4
            step_history.append({"step": len(selected_idx), "added": feature_names[best_j], "cv_score": round(best_sc, 5)})
        scores, w = _sanitize_scores(scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in selected_idx]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            "Selected sequentially via forward CV gain", "Not selected before feature budget k",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"steps": step_history}, warnings)

    if method_id in {"backward_elimination", "sbs"}:
        active = list(range(n_features))
        elim_order: List[Tuple[int, float]] = []
        while len(active) > k:
            best_remove = active[0]
            best_remaining_sc = -np.inf
            for j in active:
                cand = [idx for idx in active if idx != j]
                sc = _eval_subset_cv(X, y_1d, cand, problem_type, cv, random_state)
                if sc > best_remaining_sc:
                    best_remaining_sc = sc
                    best_remove = j
            active.remove(best_remove)
            elim_order.append((best_remove, best_remaining_sc))
        final_sc = _eval_subset_cv(X, y_1d, active, problem_type, cv, random_state)
        scores = np.zeros(n_features, dtype=float)
        for rank_pos, (j, _) in enumerate(elim_order, start=1):
            scores[j] = rank_pos / max(1, n_features)
        for j in active:
            scores[j] = 1.0 + max(0.0, final_sc)
        scores, w = _sanitize_scores(scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in active]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Retained after backward elimination (CV={final_sc:.4f})", "Eliminated with minimal CV loss",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"final_cv_score": round(final_sc, 5)}, warnings)

    if method_id == "rfe":
        active = list(range(n_features))
        elim_rank = np.ones(n_features, dtype=int)
        step = max(1, int(cfg.get("step", 1)))
        current_rank = n_features
        last_imp = np.zeros(n_features, dtype=float)
        while len(active) > k:
            est = _make_base_estimator(problem_type, random_state=random_state)
            est.fit(X[:, active], y_1d)
            imp = _estimator_importance(est)
            for pos, idx in enumerate(active):
                last_imp[idx] = imp[pos]
            n_remove = min(step, len(active) - k)
            worst_pos = np.argsort(imp)[:n_remove]
            to_remove = [active[p] for p in sorted(worst_pos, reverse=True)]
            for idx in to_remove:
                elim_rank[idx] = current_rank
                current_rank -= 1
                active.remove(idx)
        # Fit once on final subset to score retained features
        est = _make_base_estimator(problem_type, random_state=random_state)
        est.fit(X[:, active], y_1d)
        final_imp = _estimator_importance(est)
        scores = np.zeros(n_features, dtype=float)
        for idx in range(n_features):
            if idx in active:
                scores[idx] = 1.0 + float(final_imp[active.index(idx)])
            else:
                scores[idx] = 1.0 / max(1, elim_rank[idx])
        scores, w = _sanitize_scores(scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in active]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            "Retained by RFE recursive pruning", "Pruned during RFE iterations",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"step": step}, warnings)

    if method_id == "rfecv":
        min_f = max(1, int(cfg.get("min_features_to_select", 1)))
        active = list(range(n_features))
        cv_curve: Dict[int, float] = {}
        subsets_by_k: Dict[int, List[int]] = {}
        while len(active) >= min_f:
            subsets_by_k[len(active)] = list(active)
            cv_curve[len(active)] = _eval_subset_cv(X, y_1d, active, problem_type, cv, random_state)
            if len(active) == min_f:
                break
            est = _make_base_estimator(problem_type, random_state=random_state)
            est.fit(X[:, active], y_1d)
            imp = _estimator_importance(est)
            worst = int(np.argmin(imp))
            active.pop(worst)
        optimal_k = max(cv_curve.keys(), key=lambda sz: (cv_curve[sz], -sz))
        best_active = subsets_by_k[optimal_k]
        est = _make_base_estimator(problem_type, random_state=random_state)
        est.fit(X[:, best_active], y_1d)
        best_imp = _estimator_importance(est)
        scores = np.zeros(n_features, dtype=float)
        for pos, idx in enumerate(best_active):
            scores[idx] = 1.0 + float(best_imp[pos])
        scores, w = _sanitize_scores(scores, feature_names)
        warnings.extend(w)
        selected = [feature_names[i] for i in best_active]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Selected by RFECV optimal subset (k*={optimal_k}, CV={cv_curve[optimal_k]:.4f})",
            "Pruned by RFECV",
        )
        return SelectionOutput(
            method_id, selected, dict(zip(feature_names, scores.tolist())), rankings,
            {"optimal_k": optimal_k, "cv_curve": {str(sz): round(sc, 5) for sz, sc in sorted(cv_curve.items())}},
            warnings,
        )

    raise ValueError(f"Unsupported wrapper method: '{method_id}'.")
