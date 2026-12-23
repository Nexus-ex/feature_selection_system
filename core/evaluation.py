"""Leakage-free model evaluation comparing baseline vs selected-feature models."""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from algorithms.wrapper_methods import _FastRidgeFallback
from core.feature_selector import FeatureSelectionRunResult, FeatureSelector
from core.preprocessing import LeakageSafePreprocessor
from core.validation import ValidationError

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


@dataclass
class EvaluationComparison:
    """Holdout + cross-validation comparison between baseline and selected features."""

    problem_type: str
    cv_strategy: str
    method_id: str
    method_name: str
    baseline_metrics: Dict[str, Any]
    selected_metrics: Dict[str, Any]
    metric_deltas: Dict[str, float]
    cv_baseline_mean: Optional[float]
    cv_selected_mean: Optional[float]
    n_features_baseline: int
    n_features_selected: int
    n_features_removed: int
    feature_reduction_pct: float
    baseline_train_time: float
    selected_train_time: float
    selection_time: float
    selected_features: List[str]
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    note: str = (
        "Feature selection improves compactness and can reduce overfitting or training cost, "
        "but does not guarantee higher accuracy on every dataset."
    )


class ModelEvaluator:
    """Evaluates baseline vs selected-feature pipelines without data leakage."""

    @staticmethod
    def split_train_test(
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        problem_type: str,
        test_size: float = 0.2,
        random_state: int = 42,
        is_time_series: bool = False,
        group_col: Optional[str] = None,
        deduplicate: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Optional[pd.Series], Optional[pd.Series]]:
        """
        Split dataset BEFORE any supervised preprocessing or feature selection.
        Supports stratified, random, group-based, and chronological time-series splits.
        """
        work = df.copy()
        work = work.dropna(subset=[target_col])
        if deduplicate:
            work = work.drop_duplicates()
        if len(work) < 4:
            raise ValidationError("At least 4 valid non-duplicate rows are required for train/test evaluation.")

        X = work[feature_cols].reset_index(drop=True)
        y = work[target_col].reset_index(drop=True)
        groups = work[group_col].reset_index(drop=True) if (group_col and group_col in work.columns) else None
        n = len(X)
        n_test = max(1, min(n - 2, int(round(n * test_size))))

        if is_time_series:
            split_at = n - n_test
            return (
                X.iloc[:split_at].reset_index(drop=True),
                X.iloc[split_at:].reset_index(drop=True),
                y.iloc[:split_at].reset_index(drop=True),
                y.iloc[split_at:].reset_index(drop=True),
                groups.iloc[:split_at].reset_index(drop=True) if groups is not None else None,
                groups.iloc[split_at:].reset_index(drop=True) if groups is not None else None,
            )

        if groups is not None and groups.nunique() >= 2:
            uniq_g = list(groups.unique())
            rng = np.random.default_rng(random_state)
            rng.shuffle(uniq_g)
            n_test_g = max(1, int(round(len(uniq_g) * test_size)))
            test_g = set(uniq_g[:n_test_g])
            mask_test = groups.isin(test_g).to_numpy()
            if mask_test.all() or (~mask_test).all():
                mask_test = np.zeros(n, dtype=bool)
                mask_test[-n_test:] = True
            return (
                X.loc[~mask_test].reset_index(drop=True),
                X.loc[mask_test].reset_index(drop=True),
                y.loc[~mask_test].reset_index(drop=True),
                y.loc[mask_test].reset_index(drop=True),
                groups.loc[~mask_test].reset_index(drop=True),
                groups.loc[mask_test].reset_index(drop=True),
            )

        rng = np.random.default_rng(random_state)
        if problem_type in {"binary_classification", "multiclass_classification"}:
            vc = y.value_counts()
            if len(vc) >= 2 and int(vc.min()) >= 2:
                tr_idx, te_idx = [], []
                for cls_val in vc.index:
                    c_idx = np.where(y.to_numpy() == cls_val)[0]
                    rng.shuffle(c_idx)
                    c_te = max(1, min(len(c_idx) - 1, int(round(len(c_idx) * test_size))))
                    te_idx.extend(c_idx[:c_te].tolist())
                    tr_idx.extend(c_idx[c_te:].tolist())
                return (
                    X.iloc[tr_idx].reset_index(drop=True),
                    X.iloc[te_idx].reset_index(drop=True),
                    y.iloc[tr_idx].reset_index(drop=True),
                    y.iloc[te_idx].reset_index(drop=True),
                    None,
                    None,
                )

        perm = rng.permutation(n)
        te_idx = perm[:n_test]
        tr_idx = perm[n_test:]
        return (
            X.iloc[tr_idx].reset_index(drop=True),
            X.iloc[te_idx].reset_index(drop=True),
            y.iloc[tr_idx].reset_index(drop=True),
            y.iloc[te_idx].reset_index(drop=True),
            None,
            None,
        )

    @staticmethod
    def _build_estimator(problem_type: str, estimator_name: str = "auto", random_state: int = 42) -> Any:
        if HAS_SKLEARN:
            if problem_type == "regression":
                if estimator_name == "ridge":
                    from sklearn.linear_model import Ridge
                    return Ridge(alpha=1.0, random_state=random_state)
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(n_estimators=80, random_state=random_state)
            else:
                if estimator_name == "logistic":
                    from sklearn.linear_model import LogisticRegression
                    return LogisticRegression(max_iter=1000, random_state=random_state)
                from sklearn.ensemble import RandomForestClassifier
                return RandomForestClassifier(n_estimators=80, random_state=random_state)
        return _FastRidgeFallback(problem_type=problem_type, alpha=1.0)

    @staticmethod
    def _predict_and_score(
        est: Any, X_te: np.ndarray, y_te: np.ndarray, problem_type: str
    ) -> Tuple[Dict[str, Any], Optional[List[List[int]]], List[str]]:
        if problem_type == "regression":
            if hasattr(est, "predict"):
                y_pred = np.asarray(est.predict(X_te), dtype=float)
            else:
                y_pred = X_te @ est.coef_ + est.intercept_
            y_true = y_te.astype(float)
            mae = float(np.mean(np.abs(y_true - y_pred)))
            mse = float(np.mean((y_true - y_pred) ** 2))
            rmse = float(np.sqrt(mse))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / max(ss_tot, 1e-12))
            return {"mae": round(mae, 5), "mse": round(mse, 5), "rmse": round(rmse, 5), "r2": round(r2, 5)}, None, []

        # Classification
        classes = sorted(np.unique(y_te).tolist(), key=lambda v: str(v))
        if hasattr(est, "predict"):
            y_pred = np.asarray(est.predict(X_te))
            y_prob = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
        else:
            if len(est.classes_) <= 2:
                raw = X_te @ est.coef_ + est.intercept_
                y_pred = np.where(raw >= 0.5, est.classes_[-1], est.classes_[0])
                p1 = np.clip(raw, 0.0, 1.0)
                y_prob = np.column_stack([1.0 - p1, p1])
            else:
                raw = X_te @ est.coef_.T + est.intercept_
                y_pred = est.classes_[np.argmax(raw, axis=1)]
                y_prob = None

        acc = float(np.mean(y_pred == y_te))
        all_labels = sorted(set(y_te.tolist()) | set(y_pred.tolist()), key=lambda v: str(v))
        label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}
        cm = np.zeros((len(all_labels), len(all_labels)), dtype=int)
        for yt, yp in zip(y_te, y_pred):
            cm[label_to_idx[yt], label_to_idx[yp]] += 1

        precs, recs, f1s, supports = [], [], [], []
        for i in range(len(all_labels)):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            sup = int(cm[i, :].sum())
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            precs.append(p)
            recs.append(r)
            f1s.append(f1)
            supports.append(sup)

        tot_sup = max(1, sum(supports))
        w_prec = sum(p * s for p, s in zip(precs, supports)) / tot_sup
        w_rec = sum(r * s for r, s in zip(recs, supports)) / tot_sup
        w_f1 = sum(f * s for f, s in zip(f1s, supports)) / tot_sup

        metrics: Dict[str, Any] = {
            "accuracy": round(acc, 5),
            "precision": round(w_prec, 5),
            "recall": round(w_rec, 5),
            "f1": round(w_f1, 5),
        }

        # ROC-AUC for binary classification
        if len(classes) == 2 and y_prob is not None and y_prob.shape[1] == 2:
            pos_label = classes[-1]
            y_bin = (y_te == pos_label).astype(int)
            if len(np.unique(y_bin)) == 2:
                metrics["roc_auc"] = round(ModelEvaluator._binary_roc_auc(y_bin, y_prob[:, 1]), 5)

        return metrics, cm.tolist(), [str(l) for l in all_labels]

    @staticmethod
    def _binary_roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
        order = np.argsort(-y_score)
        y_sorted = y_true_bin[order]
        n_pos = int(y_sorted.sum())
        n_neg = len(y_sorted) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        tps = np.cumsum(y_sorted)
        fps = np.cumsum(1 - y_sorted)
        tpr = np.concatenate([[0.0], tps / n_pos])
        fpr = np.concatenate([[0.0], fps / n_neg])
        return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    def evaluate_comparison(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        method_id: str,
        problem_type: str,
        k: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        test_size: float = 0.2,
        cv_folds: int = 3,
        is_time_series: bool = False,
        group_col: Optional[str] = None,
        estimator_name: str = "auto",
        random_state: int = 42,
    ) -> Tuple[EvaluationComparison, FeatureSelectionRunResult]:
        """
        Full leakage-free evaluation:
        1. Split train/test first.
        2. Fit preprocessing & feature selection strictly on X_train, y_train.
        3. Evaluate baseline (all features) and selected-feature models on untouched X_test, y_test.
        4. Run fold-isolated CV on training data where feature selection is re-fit inside every fold.
        """
        X_tr, X_te, y_tr, y_te, g_tr, _ = self.split_train_test(
            df,
            target_col,
            feature_cols,
            problem_type,
            test_size=test_size,
            random_state=random_state,
            is_time_series=is_time_series,
            group_col=group_col,
        )

        # Encode target consistently for model fitting
        if problem_type == "regression":
            y_tr_arr = pd.to_numeric(y_tr, errors="coerce").to_numpy(dtype=float)
            y_te_arr = pd.to_numeric(y_te, errors="coerce").to_numpy(dtype=float)
        else:
            y_tr_arr = y_tr.astype(str).to_numpy()
            y_te_arr = y_te.astype(str).to_numpy()

        # 1. Feature selection strictly on training split
        selector = FeatureSelector()
        sel_result = selector.select_on_train(
            X_tr, y_tr_arr, method_id=method_id, problem_type=problem_type, k=k, params=params, random_state=random_state
        )

        # 2. Baseline model on all eligible features (fit preprocessor on X_tr only)
        t0 = time.perf_counter()
        base_prep = LeakageSafePreprocessor(scaling="standard")
        X_tr_base = base_prep.fit_transform(X_tr)
        X_te_base = base_prep.transform(X_te)
        base_est = self._build_estimator(problem_type, estimator_name=estimator_name, random_state=random_state)
        base_est.fit(X_tr_base, y_tr_arr)
        base_train_time = time.perf_counter() - t0
        base_metrics, _, _ = self._predict_and_score(base_est, X_te_base, y_te_arr, problem_type)

        # 3. Selected-features model (fit preprocessor on X_tr[selected] only)
        sel_cols = sel_result.selected_features
        t1 = time.perf_counter()
        sel_prep = LeakageSafePreprocessor(scaling="standard")
        X_tr_sel = sel_prep.fit_transform(X_tr[sel_cols])
        X_te_sel = sel_prep.transform(X_te[sel_cols])
        sel_est = self._build_estimator(problem_type, estimator_name=estimator_name, random_state=random_state)
        sel_est.fit(X_tr_sel, y_tr_arr)
        sel_train_time = time.perf_counter() - t1
        sel_metrics, cm, labels = self._predict_and_score(sel_est, X_te_sel, y_te_arr, problem_type)

        # 4. Fold-isolated CV (feature selection re-fitted inside each fold!)
        cv_strategy, cv_base_mean, cv_sel_mean = self._fold_isolated_cv(
            X_tr,
            y_tr_arr,
            method_id=method_id,
            problem_type=problem_type,
            k=k,
            params=params,
            cv_folds=cv_folds,
            is_time_series=is_time_series,
            groups=g_tr,
            estimator_name=estimator_name,
            random_state=random_state,
        )

        deltas: Dict[str, float] = {}
        for m_key in base_metrics:
            if m_key in sel_metrics and isinstance(base_metrics[m_key], (int, float)):
                deltas[m_key] = round(float(sel_metrics[m_key]) - float(base_metrics[m_key]), 5)

        n_base = len(feature_cols)
        n_sel = len(sel_cols)
        comp = EvaluationComparison(
            problem_type=problem_type,
            cv_strategy=cv_strategy,
            method_id=method_id,
            method_name=sel_result.method_name,
            baseline_metrics=base_metrics,
            selected_metrics=sel_metrics,
            metric_deltas=deltas,
            cv_baseline_mean=cv_base_mean,
            cv_selected_mean=cv_sel_mean,
            n_features_baseline=n_base,
            n_features_selected=n_sel,
            n_features_removed=n_base - n_sel,
            feature_reduction_pct=round(((n_base - n_sel) / max(1, n_base)) * 100.0, 2),
            baseline_train_time=round(base_train_time, 4),
            selected_train_time=round(sel_train_time, 4),
            selection_time=sel_result.runtime_seconds,
            selected_features=sel_cols,
            confusion_matrix=cm,
            class_labels=labels,
            warnings=list(sel_result.warnings),
        )
        return comp, sel_result

    def _fold_isolated_cv(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        method_id: str,
        problem_type: str,
        k: Optional[int],
        params: Optional[Dict[str, Any]],
        cv_folds: int,
        is_time_series: bool,
        groups: Optional[pd.Series],
        estimator_name: str,
        random_state: int,
    ) -> Tuple[str, Optional[float], Optional[float]]:
        """Run K-Fold / StratifiedKFold / GroupKFold / TimeSeriesSplit with selection inside each fold."""
        n = len(X)
        n_splits = max(2, min(cv_folds, n // 2))
        if n < 6:
            return "Holdout Only (too few samples for CV)", None, None

        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        if is_time_series:
            strategy = f"TimeSeriesSplit ({n_splits} folds)"
            fold_size = max(2, n // (n_splits + 1))
            for i in range(1, n_splits + 1):
                tr_end = i * fold_size
                va_end = min(n, (i + 1) * fold_size)
                if tr_end >= 2 and va_end > tr_end:
                    splits.append((np.arange(0, tr_end), np.arange(tr_end, va_end)))
        elif groups is not None and groups.nunique() >= 2:
            n_g = min(n_splits, int(groups.nunique()))
            strategy = f"GroupKFold ({n_g} folds)"
            uniq_g = np.array(sorted(groups.unique(), key=str))
            g_folds = np.array_split(uniq_g, n_g)
            g_arr = groups.to_numpy()
            for i in range(n_g):
                va_mask = np.isin(g_arr, g_folds[i])
                tr_idx = np.where(~va_mask)[0]
                va_idx = np.where(va_mask)[0]
                if len(tr_idx) >= 2 and len(va_idx) >= 1:
                    splits.append((tr_idx, va_idx))
        elif problem_type in {"binary_classification", "multiclass_classification"}:
            classes, cnts = np.unique(y, return_counts=True)
            min_c = int(cnts.min()) if len(cnts) > 0 else 0
            if min_c >= 2:
                eff_splits = min(n_splits, min_c)
                strategy = f"StratifiedKFold ({eff_splits} folds)"
                buckets: List[List[int]] = [[] for _ in range(eff_splits)]
                for c in classes:
                    c_idx = np.where(y == c)[0]
                    for pos, si in enumerate(c_idx):
                        buckets[pos % eff_splits].append(int(si))
                for i in range(eff_splits):
                    va = np.array(buckets[i], dtype=int)
                    tr = np.array([x for j in range(eff_splits) if j != i for x in buckets[j]], dtype=int)
                    if len(tr) >= 2 and len(va) >= 1:
                        splits.append((tr, va))
            else:
                strategy = f"KFold ({n_splits} folds)"
                folds = np.array_split(np.arange(n), n_splits)
                for i in range(n_splits):
                    splits.append((np.concatenate([folds[j] for j in range(n_splits) if j != i]), folds[i]))
        else:
            strategy = f"KFold ({n_splits} folds)"
            folds = np.array_split(np.arange(n), n_splits)
            for i in range(n_splits):
                splits.append((np.concatenate([folds[j] for j in range(n_splits) if j != i]), folds[i]))

        primary_metric = "r2" if problem_type == "regression" else "f1"
        base_scores, sel_scores = [], []
        selector = FeatureSelector()

        for tr_idx, va_idx in splits:
            if problem_type != "regression" and len(np.unique(y[tr_idx])) < 2:
                continue
            X_f_tr, X_f_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_f_tr, y_f_va = y[tr_idx], y[va_idx]

            # Baseline fold
            p_base = LeakageSafePreprocessor(scaling="standard")
            Xb_tr = p_base.fit_transform(X_f_tr)
            Xb_va = p_base.transform(X_f_va)
            eb = self._build_estimator(problem_type, estimator_name=estimator_name, random_state=random_state)
            eb.fit(Xb_tr, y_f_tr)
            mb, _, _ = self._predict_and_score(eb, Xb_va, y_f_va, problem_type)
            base_scores.append(float(mb[primary_metric]))

            # Selected fold (selector fit strictly inside training fold!)
            sel_fold = selector.select_on_train(
                X_f_tr, y_f_tr, method_id=method_id, problem_type=problem_type, k=k, params=params, random_state=random_state
            )
            p_sel = LeakageSafePreprocessor(scaling="standard")
            Xs_tr = p_sel.fit_transform(X_f_tr[sel_fold.selected_features])
            Xs_va = p_sel.transform(X_f_va[sel_fold.selected_features])
            es = self._build_estimator(problem_type, estimator_name=estimator_name, random_state=random_state)
            es.fit(Xs_tr, y_f_tr)
            ms, _, _ = self._predict_and_score(es, Xs_va, y_f_va, problem_type)
            sel_scores.append(float(ms[primary_metric]))

        if not base_scores:
            return strategy, None, None
        return strategy, round(float(np.mean(base_scores)), 5), round(float(np.mean(sel_scores)), 5)
