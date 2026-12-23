"""Dataset profiling, problem classification, leakage detection, and fact extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from core.validation import DatasetValidator, ValidationError


ID_PATTERNS = re.compile(
    r"(^id$|_id$|^uuid$|^guid$|index$|row_?num|record_?id|customer_?id|user_?id|patient_?id|transaction_?id)",
    re.IGNORECASE,
)
DATE_PATTERNS = re.compile(
    r"(date|time|timestamp|created_at|updated_at|_dt$|_ts$|datetime)",
    re.IGNORECASE,
)
LEAKAGE_PATTERNS = re.compile(
    r"(leak|target_copy|label_copy|ground_truth|post_|after_|outcome_|future_|actual_target)",
    re.IGNORECASE,
)
TARGET_PATTERNS = re.compile(
    r"(^target$|^label$|^class$|^y$|^outcome$|^status$|^churn$|^fraud$|^default$|^price$|^salary$|^diagnosis$|^survived$|^sales$)",
    re.IGNORECASE,
)


@dataclass
class DatasetProfile:
    """Comprehensive statistical and structural profile of a dataset."""

    n_rows: int
    n_cols: int
    n_features: int
    feature_columns: List[str]
    numerical_features: List[str]
    categorical_features: List[str]
    boolean_features: List[str]
    date_columns: List[str]
    id_columns: List[str]
    excessive_missing_columns: List[str]
    potential_leakage_columns: List[Dict[str, Any]]
    constant_features: List[str]
    near_constant_features: List[str]
    high_cardinality_features: List[str]
    rare_category_features: List[str]
    missing_values_total: int
    missing_pct: float
    missing_per_column: Dict[str, float]
    n_duplicate_rows: int
    has_duplicate_column_names: bool
    unique_counts: Dict[str, int]
    memory_usage_mb: float
    target_column: Optional[Union[str, List[str]]]
    suggested_targets: List[str]
    problem_type: str
    target_distribution: Dict[str, Any]
    n_target_classes: int
    min_class_count: int
    imbalance_ratio: float
    target_has_missing: bool
    target_is_constant: bool
    target_is_skewed: bool
    target_high_cardinality_numeric: bool
    has_negative_values: bool
    has_infinite_values: bool
    has_outliers: bool
    has_mixed_scales: bool
    correlation_matrix: pd.DataFrame
    redundant_pairs: List[Tuple[str, str, float]]
    redundant_groups: List[List[str]]
    has_high_redundancy: bool
    has_perfect_collinearity: bool
    column_summary: pd.DataFrame
    warnings: List[str] = field(default_factory=list)

    def to_facts(self, user_requirements: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Convert dataset profile + user preferences into facts for the inference engine."""
        req = user_requirements or {}
        n_feat = self.n_features
        n_samp = self.n_rows
        requested_k = req.get("n_features_to_select")
        auto_k = req.get("auto_select_k", requested_k is None)
        target_k_small = bool(
            requested_k is not None and n_feat > 0 and (requested_k <= max(5, int(0.25 * n_feat)))
        )
        max_memory_mb = float(req.get("max_memory_mb", 1024.0))
        max_execution_time = float(req.get("max_execution_time", 60.0))

        facts: Dict[str, Any] = {
            "n_samples": n_samp,
            "n_features": n_feat,
            "n_numerical_features": len(self.numerical_features),
            "n_categorical_features": len(self.categorical_features),
            "n_boolean_features": len(self.boolean_features),
            "has_numerical_features": len(self.numerical_features) > 0,
            "has_categorical_features": len(self.categorical_features) > 0,
            "has_boolean_features": len(self.boolean_features) > 0,
            "non_negative_or_encodable": (not self.has_negative_values) or len(self.categorical_features) > 0 or len(self.boolean_features) > 0,
            "has_negative_values": self.has_negative_values,
            "has_negative_values_only": self.has_negative_values and len(self.categorical_features) == 0 and len(self.boolean_features) == 0,
            "has_infinite_values": self.has_infinite_values,
            "has_outliers": self.has_outliers,
            "has_mixed_scales": self.has_mixed_scales,
            "missing_pct": round(self.missing_pct, 4),
            "has_excessive_missing_cols": len(self.excessive_missing_columns) > 0,
            "n_duplicate_rows": self.n_duplicate_rows,
            "has_duplicate_column_names": self.has_duplicate_column_names,
            "n_constant_features": len(self.constant_features),
            "n_near_constant_features": len(self.near_constant_features),
            "all_features_constant": n_feat > 0 and len(self.constant_features) >= n_feat,
            "has_high_cardinality": len(self.high_cardinality_features) > 0,
            "has_rare_categories": len(self.rare_category_features) > 0,
            "has_id_columns": len(self.id_columns) > 0,
            "has_date_columns": len(self.date_columns) > 0,
            "has_potential_leakage_cols": len(self.potential_leakage_columns) > 0,
            "has_high_redundancy": self.has_high_redundancy,
            "has_perfect_collinearity": self.has_perfect_collinearity,
            "problem_type": self.problem_type,
            "n_target_classes": self.n_target_classes,
            "min_class_count": self.min_class_count,
            "imbalance_ratio": round(self.imbalance_ratio, 4),
            "is_imbalanced": self.imbalance_ratio >= 3.0,
            "target_has_missing": self.target_has_missing,
            "target_is_constant": self.target_is_constant,
            "target_is_skewed": self.target_is_skewed,
            "target_high_cardinality_numeric": self.target_high_cardinality_numeric,
            "is_high_p_low_n": n_feat >= n_samp and n_feat >= 5,
            "memory_usage_mb": round(self.memory_usage_mb, 4),
            "memory_pressure_high": self.memory_usage_mb >= 0.4 * max_memory_mb,
            "compute_budget": req.get("compute_budget", "medium"),
            "optimization_goal": req.get("optimization_goal", "balanced"),
            "interpretability_priority": req.get("interpretability_priority", "medium"),
            "expect_nonlinear": bool(req.get("expect_nonlinear", False)),
            "redundancy_reduction_required": bool(req.get("redundancy_reduction_required", self.has_high_redundancy)),
            "feature_reduction_mandatory": bool(req.get("feature_reduction_mandatory", False)),
            "is_time_series": bool(req.get("is_time_series", False)),
            "has_group_structure": bool(req.get("has_group_structure", False)),
            "auto_select_k": bool(auto_k),
            "target_k_small": target_k_small,
            "requested_k_exceeds_available": bool(requested_k is not None and requested_k > n_feat),
            "max_execution_time": max_execution_time,
            "max_memory_mb": max_memory_mb,
        }
        return facts


class DatasetAnalyzer:
    """Performs comprehensive structural, statistical, and leakage analysis of tabular datasets."""

    def __init__(
        self,
        redundancy_threshold: float = 0.85,
        near_constant_threshold: float = 0.98,
        excessive_missing_threshold: float = 0.50,
        high_cardinality_threshold: int = 30,
    ) -> None:
        self.redundancy_threshold = redundancy_threshold
        self.near_constant_threshold = near_constant_threshold
        self.excessive_missing_threshold = excessive_missing_threshold
        self.high_cardinality_threshold = high_cardinality_threshold

    def infer_likely_targets(self, df: pd.DataFrame) -> List[str]:
        """Suggest likely target columns without assuming one automatically."""
        candidates: List[Tuple[int, str]] = []
        cols = list(df.columns)
        for idx, col in enumerate(cols):
            score = 0
            name = str(col)
            if ID_PATTERNS.search(name) or DATE_PATTERNS.search(name):
                continue
            if TARGET_PATTERNS.search(name):
                score += 50
            if idx == len(cols) - 1:
                score += 20
            nunique = df[col].nunique(dropna=True)
            if 2 <= nunique <= 10:
                score += 10
            elif pd.api.types.is_numeric_dtype(df[col]) and nunique > 10:
                score += 5
            if score > 0:
                candidates.append((score, name))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        return [c for _, c in candidates[:5]]

    def classify_problem(
        self,
        df: pd.DataFrame,
        target_col: Optional[Union[str, List[str]]],
        override_problem_type: Optional[str] = None,
    ) -> str:
        """Determine problem type: binary/multiclass/multilabel classification, regression, or unsupervised."""
        if override_problem_type and override_problem_type != "auto":
            return override_problem_type
        if target_col is None or (isinstance(target_col, str) and not target_col) or (
            isinstance(target_col, list) and len(target_col) == 0
        ):
            return "unsupervised"
        if isinstance(target_col, list):
            if len(target_col) > 1:
                return "multilabel_classification"
            target_col = target_col[0]

        series = df[target_col].dropna()
        if series.empty:
            return "unsupervised"

        nunique = int(series.nunique())
        if pd.api.types.is_bool_dtype(series):
            return "binary_classification"
        if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series):
            return "binary_classification" if nunique <= 2 else "multiclass_classification"

        # Numeric target heuristic
        if nunique == 2:
            return "binary_classification"
        is_integer_like = np.all(np.isclose(series.to_numpy(dtype=float), np.round(series.to_numpy(dtype=float))))
        if is_integer_like and nunique <= min(15, max(5, int(0.05 * len(series)))):
            return "multiclass_classification"
        return "regression"

    def analyze(
        self,
        df: pd.DataFrame,
        target_col: Optional[Union[str, List[str]]] = None,
        excluded_cols: Optional[List[str]] = None,
        problem_type_override: Optional[str] = None,
    ) -> DatasetProfile:
        """Analyze a DataFrame and return a full DatasetProfile."""
        if df is None or df.empty:
            raise ValidationError("Cannot analyze an empty dataset.")

        clean_df, renamed_map = DatasetValidator.deduplicate_columns(df)
        has_dup_col_names = len(renamed_map) > 0
        warnings: List[str] = []
        if has_dup_col_names:
            warnings.append(f"Disambiguated duplicate column names: {renamed_map}")

        excluded = set(excluded_cols or [])
        target_list: List[str] = []
        if isinstance(target_col, list):
            target_list = [c for c in target_col if c in clean_df.columns]
        elif isinstance(target_col, str) and target_col in clean_df.columns:
            target_list = [target_col]

        feature_cols = [c for c in clean_df.columns if c not in excluded and c not in set(target_list)]
        n_rows, n_cols = clean_df.shape

        numerical_features: List[str] = []
        categorical_features: List[str] = []
        boolean_features: List[str] = []
        date_columns: List[str] = []
        id_columns: List[str] = []
        excessive_missing_columns: List[str] = []
        constant_features: List[str] = []
        near_constant_features: List[str] = []
        high_cardinality_features: List[str] = []
        rare_category_features: List[str] = []

        missing_per_col: Dict[str, float] = {}
        unique_counts: Dict[str, int] = {}
        col_records: List[Dict[str, Any]] = []

        for col in clean_df.columns:
            s = clean_df[col]
            miss_pct = float(s.isna().mean() * 100.0)
            nunique = int(s.nunique(dropna=True))
            missing_per_col[col] = round(miss_pct, 2)
            unique_counts[col] = nunique

            is_date = pd.api.types.is_datetime64_any_dtype(s) or (
                DATE_PATTERNS.search(col) is not None and not pd.api.types.is_numeric_dtype(s)
            )
            if is_date:
                date_columns.append(col)

            is_id = False
            if col not in set(target_list):
                if ID_PATTERNS.search(col) and nunique >= max(10, int(0.85 * max(1, n_rows))):
                    is_id = True
                elif (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) and n_rows >= 20 and nunique == n_rows:
                    is_id = True
            if is_id:
                id_columns.append(col)

            if miss_pct >= self.excessive_missing_threshold * 100.0 and col not in set(target_list):
                excessive_missing_columns.append(col)

            role = "Target" if col in set(target_list) else ("Excluded" if col in excluded else "Feature")
            ftype = "Unknown"
            if col in feature_cols:
                if pd.api.types.is_bool_dtype(s):
                    boolean_features.append(col)
                    ftype = "Boolean"
                elif pd.api.types.is_numeric_dtype(s):
                    numerical_features.append(col)
                    ftype = "Numerical"
                else:
                    categorical_features.append(col)
                    ftype = "Categorical"

                if nunique <= 1:
                    constant_features.append(col)
                else:
                    top_freq = float(s.value_counts(dropna=True, normalize=True).iloc[0])
                    if top_freq >= self.near_constant_threshold:
                        near_constant_features.append(col)

                if ftype == "Categorical":
                    if nunique >= self.high_cardinality_threshold:
                        high_cardinality_features.append(col)
                    vc = s.value_counts(dropna=True)
                    if not vc.empty and (vc <= max(1, int(0.01 * n_rows))).any():
                        rare_category_features.append(col)
            else:
                ftype = "Boolean" if pd.api.types.is_bool_dtype(s) else (
                    "Numerical" if pd.api.types.is_numeric_dtype(s) else "Categorical"
                )

            col_records.append(
                {
                    "Column": col,
                    "Role": role,
                    "Type": ftype,
                    "Dtype": str(s.dtype),
                    "Missing (%)": round(miss_pct, 2),
                    "Unique": nunique,
                    "Constant": col in constant_features,
                    "Near-Constant": col in near_constant_features,
                    "ID-Like": col in id_columns,
                    "Date-Like": col in date_columns,
                }
            )

        # Numerical checks: negative, infinite, outliers, mixed scales
        has_negative = False
        has_infinite = False
        has_outliers = False
        has_mixed_scales = False
        stds: List[float] = []
        if numerical_features:
            num_df = clean_df[numerical_features].apply(pd.to_numeric, errors="coerce")
            arr = num_df.to_numpy(dtype=float, copy=False)
            has_infinite = bool(np.isinf(arr).any())
            finite_df = num_df.replace([np.inf, -np.inf], np.nan)
            has_negative = bool((finite_df.min(skipna=True) < 0).any())
            for col in numerical_features:
                s = finite_df[col].dropna()
                if len(s) >= 10:
                    q1, q3 = s.quantile(0.25), s.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        outlier_frac = float(((s < q1 - 3.0 * iqr) | (s > q3 + 3.0 * iqr)).mean())
                        if outlier_frac >= 0.02:
                            has_outliers = True
                    std_val = float(s.std())
                    if std_val > 0:
                        stds.append(std_val)
            if len(stds) >= 2 and (max(stds) / max(min(stds), 1e-12)) >= 100.0:
                has_mixed_scales = True

        # Correlation matrix & feature redundancy
        corr_matrix = pd.DataFrame()
        redundant_pairs: List[Tuple[str, str, float]] = []
        redundant_groups: List[List[str]] = []
        has_perfect_collinearity = False
        if len(numerical_features) >= 2:
            num_corr_df = clean_df[numerical_features].replace([np.inf, -np.inf], np.nan)
            # Limit correlation matrix calculation on ultra-wide datasets to first 250 non-constant numeric cols
            non_const_num = [c for c in numerical_features if c not in constant_features][:250]
            if len(non_const_num) >= 2:
                corr_matrix = num_corr_df[non_const_num].corr(method="pearson").fillna(0.0)
                adj: Dict[str, set] = {c: set() for c in non_const_num}
                for i in range(len(non_const_num)):
                    for j in range(i + 1, len(non_const_num)):
                        val = float(corr_matrix.iat[i, j])
                        if abs(val) >= self.redundancy_threshold:
                            c1, c2 = non_const_num[i], non_const_num[j]
                            redundant_pairs.append((c1, c2, round(val, 4)))
                            adj[c1].add(c2)
                            adj[c2].add(c1)
                        if abs(val) >= 0.999:
                            has_perfect_collinearity = True
                # Connected components for correlated groups
                visited = set()
                for c in non_const_num:
                    if c not in visited and adj[c]:
                        comp: List[str] = []
                        stack = [c]
                        visited.add(c)
                        while stack:
                            curr = stack.pop()
                            comp.append(curr)
                            for nxt in adj[curr]:
                                if nxt not in visited:
                                    visited.add(nxt)
                                    stack.append(nxt)
                        redundant_groups.append(sorted(comp))

        # Problem type & target statistics
        problem_type = self.classify_problem(clean_df, target_col, problem_type_override)
        target_distribution: Dict[str, Any] = {}
        n_target_classes = 0
        min_class_count = 0
        imbalance_ratio = 1.0
        target_has_missing = False
        target_is_constant = False
        target_is_skewed = False
        target_high_card_num = False

        if target_list:
            primary_target = target_list[0]
            t_series = clean_df[primary_target]
            target_has_missing = bool(t_series.isna().any())
            t_valid = t_series.dropna()
            if len(t_valid) == 0 or t_valid.nunique() <= 1:
                target_is_constant = True
            if problem_type in {"binary_classification", "multiclass_classification"}:
                vc = t_valid.value_counts()
                target_distribution = {str(k): int(v) for k, v in vc.items()}
                n_target_classes = int(len(vc))
                min_class_count = int(vc.min()) if len(vc) > 0 else 0
                if len(vc) >= 2 and min_class_count > 0:
                    imbalance_ratio = float(vc.max() / min_class_count)
                if pd.api.types.is_numeric_dtype(t_valid) and t_valid.nunique() > 25:
                    target_high_card_num = True
            elif problem_type == "regression":
                t_num = pd.to_numeric(t_valid, errors="coerce").dropna()
                if not t_num.empty:
                    skew_val = float(t_num.skew()) if len(t_num) >= 3 else 0.0
                    target_is_skewed = abs(skew_val) >= 1.5
                    target_distribution = {
                        "mean": round(float(t_num.mean()), 4),
                        "std": round(float(t_num.std()), 4),
                        "min": round(float(t_num.min()), 4),
                        "median": round(float(t_num.median()), 4),
                        "max": round(float(t_num.max()), 4),
                        "skew": round(skew_val, 4),
                    }
            elif problem_type == "multilabel_classification":
                target_distribution = {
                    col: {str(k): int(v) for k, v in clean_df[col].dropna().value_counts().items()}
                    for col in target_list
                }
                n_target_classes = len(target_list)

        # Potential target leakage detection
        potential_leakage_columns = self._detect_leakage(
            clean_df, feature_cols, target_list, problem_type
        )

        total_cells = max(1, n_rows * n_cols)
        missing_total = int(clean_df.isna().sum().sum())
        missing_pct = float(missing_total / total_cells * 100.0)
        n_dup_rows = int(clean_df.duplicated().sum())
        memory_mb = float(clean_df.memory_usage(deep=True).sum() / (1024 * 1024))

        return DatasetProfile(
            n_rows=n_rows,
            n_cols=n_cols,
            n_features=len(feature_cols),
            feature_columns=feature_cols,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            boolean_features=boolean_features,
            date_columns=date_columns,
            id_columns=id_columns,
            excessive_missing_columns=excessive_missing_columns,
            potential_leakage_columns=potential_leakage_columns,
            constant_features=constant_features,
            near_constant_features=near_constant_features,
            high_cardinality_features=high_cardinality_features,
            rare_category_features=rare_category_features,
            missing_values_total=missing_total,
            missing_pct=missing_pct,
            missing_per_column=missing_per_col,
            n_duplicate_rows=n_dup_rows,
            has_duplicate_column_names=has_dup_col_names,
            unique_counts=unique_counts,
            memory_usage_mb=memory_mb,
            target_column=target_col,
            suggested_targets=self.infer_likely_targets(clean_df),
            problem_type=problem_type,
            target_distribution=target_distribution,
            n_target_classes=n_target_classes,
            min_class_count=min_class_count,
            imbalance_ratio=imbalance_ratio,
            target_has_missing=target_has_missing,
            target_is_constant=target_is_constant,
            target_is_skewed=target_is_skewed,
            target_high_cardinality_numeric=target_high_card_num,
            has_negative_values=has_negative,
            has_infinite_values=has_infinite,
            has_outliers=has_outliers,
            has_mixed_scales=has_mixed_scales,
            correlation_matrix=corr_matrix,
            redundant_pairs=redundant_pairs,
            redundant_groups=redundant_groups,
            has_high_redundancy=len(redundant_pairs) > 0,
            has_perfect_collinearity=has_perfect_collinearity,
            column_summary=pd.DataFrame(col_records),
            warnings=warnings,
        )

    def _detect_leakage(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_list: List[str],
        problem_type: str,
    ) -> List[Dict[str, Any]]:
        """Flag potential target leakage columns via naming heuristics and near-perfect target association."""
        flagged: List[Dict[str, Any]] = []
        if not target_list or problem_type == "unsupervised":
            return flagged

        primary_target = target_list[0]
        y_raw = df[primary_target]
        if pd.api.types.is_numeric_dtype(y_raw):
            y_num = pd.to_numeric(y_raw, errors="coerce")
        else:
            codes, _ = pd.factorize(y_raw)
            y_num = pd.Series(np.where(codes == -1, np.nan, codes.astype(float)), index=df.index)

        for col in feature_cols:
            reasons: List[str] = []
            if LEAKAGE_PATTERNS.search(col):
                reasons.append("Suspicious post-outcome or leakage column name")

            s = df[col]
            if pd.api.types.is_numeric_dtype(s) and y_num.notna().sum() >= 10:
                valid = s.replace([np.inf, -np.inf], np.nan).notna() & y_num.notna()
                if valid.sum() >= 10:
                    x_v = s[valid].to_numpy(dtype=float)
                    y_v = y_num[valid].to_numpy(dtype=float)
                    if np.std(x_v) > 0 and np.std(y_v) > 0:
                        corr = float(abs(np.corrcoef(x_v, y_v)[0, 1]))
                        if corr >= 0.985:
                            reasons.append(f"Near-perfect correlation with target (|r| = {corr:.4f})")
            elif problem_type in {"binary_classification", "multiclass_classification"}:
                valid = s.notna() & y_raw.notna()
                if valid.sum() >= 10 and s[valid].nunique() <= 50:
                    # Check if each category maps deterministically to a single target class
                    grouped = df.loc[valid].groupby(col, observed=True)[primary_target].nunique()
                    if len(grouped) >= 2 and (grouped == 1).all() and s[valid].nunique() <= max(10, int(0.2 * valid.sum())):
                        reasons.append("Categorical values map 1-to-1 with target classes")

            if reasons:
                flagged.append({"column": col, "reasons": reasons})
        return flagged
