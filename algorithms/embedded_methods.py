"""All 8 Embedded Feature Selection methods with sklearn-primary + NumPy/SciPy fallback."""

from __future__ import annotations

import importlib.util
from typing import Any, Dict, List, Optional

import numpy as np

from algorithms.filter_methods import SelectionOutput, _build_ranking_df, _encode_target_1d, _sanitize_scores

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def _soft_threshold(val: float, lam: float) -> float:
    if val > lam:
        return val - lam
    if val < -lam:
        return val + lam
    return 0.0


def _coordinate_descent_enet(
    X: np.ndarray, y: np.ndarray, alpha: float = 0.05, l1_ratio: float = 1.0, max_iter: int = 200
) -> np.ndarray:
    """Coordinate descent for Lasso (l1_ratio=1.0) and Elastic Net (0 < l1_ratio < 1)."""
    n, p = X.shape
    yc = y.astype(float) - float(np.mean(y))
    Xc = X - X.mean(axis=0)
    beta = np.zeros(p, dtype=float)
    col_sq = np.sum(Xc ** 2, axis=0) / max(1, n)
    l1 = alpha * l1_ratio
    l2 = alpha * (1.0 - l1_ratio)
    r = yc.copy()
    for _ in range(max_iter):
        max_diff = 0.0
        for j in range(p):
            if col_sq[j] <= 1e-12:
                continue
            old_b = beta[j]
            r += Xc[:, j] * old_b
            rho = float(np.dot(Xc[:, j], r)) / max(1, n)
            new_b = _soft_threshold(rho, l1) / (col_sq[j] + l2 + 1e-12)
            beta[j] = new_b
            r -= Xc[:, j] * new_b
            max_diff = max(max_diff, abs(new_b - old_b))
        if max_diff < 1e-5:
            break
    return np.abs(beta)


def _l1_logistic_fallback(X: np.ndarray, y: np.ndarray, C: float = 1.0, max_iter: int = 150) -> np.ndarray:
    """Proximal gradient L1 Logistic Regression fallback (binary or one-vs-rest multiclass)."""
    n, p = X.shape
    classes = np.unique(y)
    lam = 1.0 / max(C * n, 1e-6)
    lr = 0.25 / max(1.0, float(np.linalg.norm(X, ord=2) ** 2) / max(1, n))

    def fit_binary(y_bin: np.ndarray) -> np.ndarray:
        w = np.zeros(p, dtype=float)
        b = 0.0
        for _ in range(max_iter):
            z = np.clip(X @ w + b, -30.0, 30.0)
            prob = 1.0 / (1.0 + np.exp(-z))
            err = (prob - y_bin) / max(1, n)
            grad_w = X.T @ err
            grad_b = float(np.sum(err))
            w_new = np.array([_soft_threshold(w[j] - lr * grad_w[j], lr * lam) for j in range(p)])
            b -= lr * grad_b
            if np.max(np.abs(w_new - w)) < 1e-5:
                w = w_new
                break
            w = w_new
        return np.abs(w)

    if len(classes) <= 2:
        return fit_binary((y == classes[-1]).astype(float))
    coefs = [fit_binary((y == c).astype(float)) for c in classes]
    return np.mean(coefs, axis=0)


def _tree_ensemble_importance_fallback(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    n_estimators: int = 60,
    extra_random: bool = False,
    boosting: bool = False,
    random_state: int = 42,
) -> np.ndarray:
    """Fast depth-limited CART/stump ensemble impurity-reduction importance fallback."""
    rng = np.random.default_rng(random_state)
    n, p = X.shape
    importances = np.zeros(p, dtype=float)
    is_reg = problem_type == "regression"
    max_feat = max(1, int(np.sqrt(p))) if not boosting else p

    def impurity(y_sub: np.ndarray) -> float:
        if len(y_sub) == 0:
            return 0.0
        if is_reg:
            return float(np.var(y_sub))
        _, cnts = np.unique(y_sub, return_counts=True)
        probs = cnts / len(y_sub)
        return float(1.0 - np.sum(probs ** 2))

    y_work = y.astype(float) if is_reg else y
    residual = y_work.copy() if (boosting and is_reg) else y_work

    for _ in range(n_estimators):
        idx = rng.choice(n, size=n, replace=not extra_random) if not boosting else np.arange(n)
        Xs = X[idx]
        ys = residual[idx] if (boosting and is_reg) else y_work[idx]
        base_imp = impurity(ys)
        if base_imp <= 1e-12:
            continue
        cand_feats = rng.choice(p, size=min(p, max_feat), replace=False)
        best_gain = 0.0
        best_feat = -1
        best_mask = None
        for j in cand_feats:
            col = Xs[:, j]
            cmin, cmax = float(col.min()), float(col.max())
            if cmax - cmin <= 1e-12:
                continue
            thresholds = (
                rng.uniform(cmin, cmax, size=3)
                if extra_random
                else np.quantile(col, [0.25, 0.5, 0.75])
            )
            for thr in thresholds:
                left = col <= thr
                nl = int(left.sum())
                nr = len(ys) - nl
                if nl == 0 or nr == 0:
                    continue
                gain = base_imp - (nl / len(ys)) * impurity(ys[left]) - (nr / len(ys)) * impurity(ys[~left])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(j)
                    best_mask = left
        if best_feat >= 0 and best_gain > 0:
            importances[best_feat] += best_gain
            if boosting and is_reg and best_mask is not None:
                pred = np.zeros_like(ys, dtype=float)
                pred[best_mask] = np.mean(ys[best_mask])
                pred[~best_mask] = np.mean(ys[~best_mask])
                residual = residual - 0.1 * pred

    total = float(importances.sum())
    return importances / total if total > 1e-12 else importances


def run_embedded_method(
    method_id: str,
    X: np.ndarray,
    y: Optional[np.ndarray],
    feature_names: List[str],
    problem_type: str,
    k: int,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> SelectionOutput:
    """Execute one of the 8 embedded feature-selection methods on training data X, y."""
    if y is None or problem_type == "unsupervised":
        raise ValueError(f"Embedded method '{method_id}' requires a supervised target variable.")

    cfg = params or {}
    n_samples, n_features = X.shape
    k = max(1, min(k, n_features))
    y_1d = _encode_target_1d(y, problem_type)
    warnings: List[str] = []

    if method_id == "lasso_l1":
        if problem_type != "regression":
            raise ValueError("Lasso (L1) requires a continuous regression target.")
        alpha = float(cfg.get("alpha", 0.05))
        if HAS_SKLEARN:
            from sklearn.linear_model import Lasso
            model = Lasso(alpha=alpha, max_iter=2000, random_state=random_state)
            model.fit(X, y_1d)
            raw = np.abs(model.coef_)
        else:
            raw = _coordinate_descent_enet(X, y_1d, alpha=alpha, l1_ratio=1.0)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        nonzero = [i for i in range(n_features) if scores[i] > 1e-8]
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        if not nonzero:
            warnings.append("Lasso shrank all coefficients to zero at this alpha; selecting top-k fallback.")
            selected = [feature_names[i] for i in order[:k]]
        else:
            selected = [feature_names[i] for i in order[: min(k, len(nonzero))]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Non-zero L1 Lasso coefficient (alpha={alpha})", "Shrunk to zero or below top-k cutoff",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"alpha": alpha, "n_nonzero": len(nonzero)}, warnings)

    if method_id == "l1_logistic":
        if problem_type not in {"binary_classification", "multiclass_classification"}:
            raise ValueError("L1 Logistic Regression requires a binary or multiclass classification target.")
        C = float(cfg.get("C", 1.0))
        if HAS_SKLEARN:
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=1000, random_state=random_state)
            model.fit(X, y_1d)
            c = np.asarray(model.coef_, dtype=float)
            raw = np.mean(np.abs(c), axis=0) if c.ndim == 2 else np.abs(c)
        else:
            raw = _l1_logistic_fallback(X, y_1d, C=C)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        nonzero = [i for i in order if scores[i] > 1e-8]
        selected = [feature_names[i] for i in (nonzero[:k] if nonzero else order[:k])]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Non-zero L1 Logistic weight (C={C})", "Shrunk or below top-k cutoff",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"C": C}, warnings)

    if method_id == "elastic_net":
        if problem_type != "regression":
            raise ValueError("Elastic Net requires a continuous regression target.")
        alpha = float(cfg.get("alpha", 0.05))
        l1_ratio = float(cfg.get("l1_ratio", 0.5))
        if HAS_SKLEARN:
            from sklearn.linear_model import ElasticNet
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=2000, random_state=random_state)
            model.fit(X, y_1d)
            raw = np.abs(model.coef_)
        else:
            raw = _coordinate_descent_enet(X, y_1d, alpha=alpha, l1_ratio=l1_ratio)
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        nonzero = [i for i in order if scores[i] > 1e-8]
        selected = [feature_names[i] for i in (nonzero[:k] if nonzero else order[:k])]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Selected by Elastic Net (alpha={alpha}, l1_ratio={l1_ratio})", "Pruned by Elastic Net",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"alpha": alpha, "l1_ratio": l1_ratio}, warnings)

    if method_id in {"random_forest_importance", "extra_trees_importance", "gradient_boosting_importance", "tree_based_selection"}:
        n_est = int(cfg.get("n_estimators", 80))
        if HAS_SKLEARN:
            if method_id == "extra_trees_importance":
                from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
                cls = ExtraTreesRegressor if problem_type == "regression" else ExtraTreesClassifier
                model = cls(n_estimators=n_est, random_state=random_state)
            elif method_id == "gradient_boosting_importance":
                from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
                cls = GradientBoostingRegressor if problem_type == "regression" else GradientBoostingClassifier
                model = cls(n_estimators=n_est, random_state=random_state)
            else:
                from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
                cls = RandomForestRegressor if problem_type == "regression" else RandomForestClassifier
                model = cls(n_estimators=n_est, random_state=random_state)
            y_fit = np.asarray(y) if (problem_type == "multilabel_classification" and np.asarray(y).ndim == 2) else y_1d
            model.fit(X, y_fit)
            raw = np.asarray(model.feature_importances_, dtype=float)
        else:
            raw = _tree_ensemble_importance_fallback(
                X,
                y_1d,
                problem_type=problem_type,
                n_estimators=min(n_est, 80),
                extra_random=(method_id == "extra_trees_importance"),
                boosting=(method_id == "gradient_boosting_importance"),
                random_state=random_state,
            )
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
        selected = [feature_names[i] for i in order[:k]]
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Top-{k} embedded tree importance", "Below top-k tree importance",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"n_estimators": n_est}, warnings)

    if method_id == "select_from_model":
        threshold = cfg.get("threshold", "median")
        if HAS_SKLEARN:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            from sklearn.feature_selection import SelectFromModel
            base = (
                RandomForestRegressor(n_estimators=80, random_state=random_state)
                if problem_type == "regression"
                else RandomForestClassifier(n_estimators=80, random_state=random_state)
            )
            sfm = SelectFromModel(base, threshold=threshold, max_features=k)
            sfm.fit(X, y_1d)
            raw = np.asarray(sfm.estimator_.feature_importances_, dtype=float)
            support = sfm.get_support()
            selected = [feature_names[i] for i, keep in enumerate(support) if keep]
        else:
            raw = _tree_ensemble_importance_fallback(X, y_1d, problem_type=problem_type, n_estimators=60, random_state=random_state)
            thr_val = float(np.median(raw)) if threshold == "median" else (float(np.mean(raw)) if threshold == "mean" else float(threshold))
            order = sorted(range(n_features), key=lambda i: (-raw[i], feature_names[i]))
            selected = [feature_names[i] for i in order if raw[i] >= thr_val][:k]
        scores, w = _sanitize_scores(raw, feature_names)
        warnings.extend(w)
        if not selected:
            order = sorted(range(n_features), key=lambda i: (-scores[i], feature_names[i]))
            selected = [feature_names[i] for i in order[:k]]
            warnings.append("SelectFromModel threshold retained 0 features; applied top-k fallback.")
        rankings = _build_ranking_df(
            feature_names, scores, set(selected),
            f"Passed SelectFromModel threshold ({threshold})", "Below SelectFromModel threshold",
        )
        return SelectionOutput(method_id, selected, dict(zip(feature_names, scores.tolist())), rankings, {"threshold": threshold}, warnings)

    raise ValueError(f"Unsupported embedded method: '{method_id}'.")
