"""Leakage-safe preprocessing pipeline (fit on training split only, transform validation/test)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


@dataclass
class FittedPreprocessingState:
    """Stores parameters learned strictly from the training fold."""

    original_features: List[str]
    numerical_cols: List[str]
    categorical_cols: List[str]
    boolean_cols: List[str]
    encoded_feature_names: List[str]
    encoded_to_original: Dict[str, str]
    num_fill_values: Dict[str, float] = field(default_factory=dict)
    cat_fill_values: Dict[str, str] = field(default_factory=dict)
    cat_categories: Dict[str, List[str]] = field(default_factory=dict)
    scaler_params: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    scaling: str = "standard"
    sklearn_transformer: Any = None


class LeakageSafePreprocessor:
    """
    Fits imputation, one-hot encoding (for nominal categoricals), and scaling strictly on X_train.
    Never applies arbitrary ordinal encoding to nominal categories.
    """

    def __init__(
        self,
        num_imputation: str = "median",
        cat_imputation: str = "most_frequent",
        scaling: str = "standard",  # "standard", "minmax", "none"
        max_onehot_categories: int = 25,
    ) -> None:
        self.num_imputation = num_imputation
        self.cat_imputation = cat_imputation
        self.scaling = scaling
        self.max_onehot_categories = max_onehot_categories
        self.state_: Optional[FittedPreprocessingState] = None

    @staticmethod
    def _classify_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
        num_cols, cat_cols, bool_cols = [], [], []
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_bool_dtype(s):
                bool_cols.append(col)
            elif pd.api.types.is_numeric_dtype(s):
                num_cols.append(col)
            else:
                cat_cols.append(col)
        return num_cols, cat_cols, bool_cols

    def fit(self, X_train: pd.DataFrame) -> "LeakageSafePreprocessor":
        """Fit all preprocessing parameters strictly on X_train."""
        num_cols, cat_cols, bool_cols = self._classify_columns(X_train)
        orig_cols = list(X_train.columns)

        if HAS_SKLEARN:
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

            transformers = []
            if num_cols:
                num_steps = [("imputer", SimpleImputer(strategy=self.num_imputation))]
                if self.scaling == "standard":
                    num_steps.append(("scaler", StandardScaler()))
                elif self.scaling == "minmax":
                    num_steps.append(("scaler", MinMaxScaler()))
                transformers.append(("num", Pipeline(num_steps), num_cols))

            if bool_cols:
                transformers.append(("bool", SimpleImputer(strategy="most_frequent"), bool_cols))

            if cat_cols:
                cat_strat = "constant" if self.cat_imputation == "constant" else "most_frequent"
                cat_steps = [
                    ("imputer", SimpleImputer(strategy=cat_strat, fill_value="__MISSING__")),
                    (
                        "ohe",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                            max_categories=self.max_onehot_categories,
                        ),
                    ),
                ]
                transformers.append(("cat", Pipeline(cat_steps), cat_cols))

            ct = ColumnTransformer(transformers=transformers, remainder="drop")
            X_clean = self._sanitize_inf(X_train, num_cols)
            ct.fit(X_clean)

            enc_names: List[str] = []
            enc_to_orig: Dict[str, str] = {}
            for col in num_cols:
                enc_names.append(col)
                enc_to_orig[col] = col
            for col in bool_cols:
                enc_names.append(col)
                enc_to_orig[col] = col
            if cat_cols:
                ohe = ct.named_transformers_["cat"].named_steps["ohe"]
                for col, cats in zip(cat_cols, ohe.categories_):
                    for cat in cats:
                        ename = f"{col}__{cat}"
                        enc_names.append(ename)
                        enc_to_orig[ename] = col

            self.state_ = FittedPreprocessingState(
                original_features=orig_cols,
                numerical_cols=num_cols,
                categorical_cols=cat_cols,
                boolean_cols=bool_cols,
                encoded_feature_names=enc_names,
                encoded_to_original=enc_to_orig,
                scaling=self.scaling,
                sklearn_transformer=ct,
            )
            return self

        # Pure Pandas/NumPy fallback (strictly fit on X_train)
        X_clean = self._sanitize_inf(X_train, num_cols)
        num_fill: Dict[str, float] = {}
        scaler_params: Dict[str, Tuple[float, float]] = {}
        for col in num_cols:
            s = pd.to_numeric(X_clean[col], errors="coerce")
            if s.notna().any():
                val = float(s.median() if self.num_imputation == "median" else s.mean())
            else:
                val = 0.0
            num_fill[col] = val
            filled = s.fillna(val).to_numpy(dtype=float)
            if self.scaling == "standard":
                mu = float(np.mean(filled))
                sd = float(np.std(filled))
                scaler_params[col] = (mu, sd if sd > 1e-12 else 1.0)
            elif self.scaling == "minmax":
                mn = float(np.min(filled))
                rng = float(np.max(filled) - mn)
                scaler_params[col] = (mn, rng if rng > 1e-12 else 1.0)

        cat_fill: Dict[str, str] = {}
        cat_cats: Dict[str, List[str]] = {}
        for col in cat_cols:
            s = X_clean[col].astype("object")
            non_null = s.dropna().astype(str)
            if self.cat_imputation == "constant" or non_null.empty:
                fill_v = "__MISSING__"
            else:
                fill_v = str(non_null.value_counts().index[0])
            cat_fill[col] = fill_v
            filled_cat = s.fillna(fill_v).astype(str)
            top_cats = list(filled_cat.value_counts().index[: self.max_onehot_categories])
            cat_cats[col] = sorted(top_cats)

        enc_names = []
        enc_to_orig = {}
        for col in num_cols:
            enc_names.append(col)
            enc_to_orig[col] = col
        for col in bool_cols:
            enc_names.append(col)
            enc_to_orig[col] = col
        for col in cat_cols:
            for cat in cat_cats[col]:
                ename = f"{col}__{cat}"
                enc_names.append(ename)
                enc_to_orig[ename] = col

        self.state_ = FittedPreprocessingState(
            original_features=orig_cols,
            numerical_cols=num_cols,
            categorical_cols=cat_cols,
            boolean_cols=bool_cols,
            encoded_feature_names=enc_names,
            encoded_to_original=enc_to_orig,
            num_fill_values=num_fill,
            cat_fill_values=cat_fill,
            cat_categories=cat_cats,
            scaler_params=scaler_params,
            scaling=self.scaling,
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform any split using parameters fitted strictly on X_train."""
        if self.state_ is None:
            raise RuntimeError("Preprocessor must be fitted on training data before calling transform().")
        st = self.state_
        X_clean = self._sanitize_inf(X, st.numerical_cols)

        if HAS_SKLEARN and st.sklearn_transformer is not None:
            out = st.sklearn_transformer.transform(X_clean)
            return np.asarray(out, dtype=float)

        blocks: List[np.ndarray] = []
        for col in st.numerical_cols:
            s = pd.to_numeric(X_clean[col], errors="coerce").fillna(st.num_fill_values[col]).to_numpy(dtype=float)
            if st.scaling in {"standard", "minmax"} and col in st.scaler_params:
                offset, scale = st.scaler_params[col]
                s = (s - offset) / scale
            blocks.append(s[:, None])

        for col in st.boolean_cols:
            s = X_clean[col].fillna(False).astype(float).to_numpy(dtype=float)
            blocks.append(s[:, None])

        for col in st.categorical_cols:
            s = X_clean[col].astype("object").fillna(st.cat_fill_values[col]).astype(str).to_numpy()
            for cat in st.cat_categories[col]:
                blocks.append((s == cat).astype(float)[:, None])

        if not blocks:
            return np.zeros((len(X), 0), dtype=float)
        return np.hstack(blocks)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    @staticmethod
    def _sanitize_inf(df: pd.DataFrame, num_cols: List[str]) -> pd.DataFrame:
        out = df.copy()
        for col in num_cols:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return out
