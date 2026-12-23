"""Input, dataset, parameter, and file validation utilities with edge-case handling."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class ValidationError(ValueError):
    """Raised when dataset, parameter, or rule inputs violate hard safety constraints."""


@dataclass
class ValidationReport:
    """Structured result of dataset validation."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    sanitized_columns: Dict[str, str] = field(default_factory=dict)


class DatasetValidator:
    """Validates uploaded files, DataFrames, targets, and feature-selection parameters."""

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}
    DEFAULT_MAX_FILE_MB = 200.0
    DEFAULT_MAX_ROWS = 500_000
    DEFAULT_MAX_FEATURES = 5_000

    @classmethod
    def load_file(
        cls,
        file_obj: Union[str, os.PathLike, BinaryIO],
        filename: Optional[str] = None,
        max_file_mb: float = DEFAULT_MAX_FILE_MB,
    ) -> pd.DataFrame:
        """Safely load CSV, Excel, or Parquet files with comprehensive error handling."""
        if isinstance(file_obj, (str, os.PathLike)):
            path = str(file_obj)
            if not os.path.exists(path):
                raise ValidationError(f"File not found: {path}")
            size_bytes = os.path.getsize(path)
            if size_bytes == 0:
                raise ValidationError("The uploaded file is empty (0 bytes).")
            if size_bytes > max_file_mb * 1024 * 1024:
                raise ValidationError(
                    f"File size ({size_bytes / (1024**2):.1f} MB) exceeds the {max_file_mb:.0f} MB safety limit."
                )
            ext = os.path.splitext(path)[1].lower()
            if ext not in cls.SUPPORTED_EXTENSIONS:
                raise ValidationError(
                    f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(cls.SUPPORTED_EXTENSIONS))}."
                )
            return cls._read_by_extension(path, ext)

        # File-like stream (e.g. Streamlit UploadedFile or BytesIO)
        name = filename or getattr(file_obj, "name", "")
        ext = os.path.splitext(name)[1].lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValidationError(
                f"Unsupported file format '{ext or 'unknown'}'. Supported formats: CSV, Excel (.xlsx/.xls), Parquet."
            )

        raw = file_obj.read()
        if not raw:
            raise ValidationError("The uploaded file is empty (0 bytes).")
        if len(raw) > max_file_mb * 1024 * 1024:
            raise ValidationError(
                f"File size ({len(raw) / (1024**2):.1f} MB) exceeds the {max_file_mb:.0f} MB safety limit."
            )
        return cls._read_by_extension(io.BytesIO(raw), ext)

    @classmethod
    def _read_by_extension(cls, source: Any, ext: str) -> pd.DataFrame:
        try:
            if ext == ".csv":
                try:
                    df = pd.read_csv(source, encoding="utf-8")
                except UnicodeDecodeError:
                    if hasattr(source, "seek"):
                        source.seek(0)
                    df = pd.read_csv(source, encoding="latin-1")
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(source)
            elif ext == ".parquet":
                df = pd.read_parquet(source)
            else:
                raise ValidationError(f"Unsupported file format '{ext}'.")
        except ValidationError:
            raise
        except pd.errors.EmptyDataError as exc:
            raise ValidationError("The file contains no parseable data or columns.") from exc
        except Exception as exc:
            raise ValidationError(f"Failed to read file ({ext}): {exc}") from exc

        if df is None or df.empty or len(df.columns) == 0:
            raise ValidationError("Loaded dataset is empty (0 rows or 0 columns).")
        return df

    @classmethod
    def deduplicate_columns(cls, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """Ensure all column names are unique strings; returns copy if renamed."""
        seen: Dict[str, int] = {}
        new_cols: List[str] = []
        mapping: Dict[str, str] = {}
        changed = False
        for idx, col in enumerate(df.columns):
            base = str(col).strip() if col is not None and str(col).strip() != "" else f"unnamed_{idx}"
            if base in seen:
                seen[base] += 1
                new_name = f"{base}__dup{seen[base]}"
                mapping[f"{base} (col {idx})"] = new_name
                changed = True
            else:
                seen[base] = 0
                new_name = base
                if new_name != col:
                    changed = True
            new_cols.append(new_name)
        if changed:
            out = df.copy()
            out.columns = new_cols
            return out, mapping
        return df, mapping

    @classmethod
    def validate_dataframe(
        cls,
        df: pd.DataFrame,
        target_col: Optional[Union[str, List[str]]] = None,
        excluded_cols: Optional[List[str]] = None,
        max_rows: int = DEFAULT_MAX_ROWS,
        max_features: int = DEFAULT_MAX_FEATURES,
    ) -> ValidationReport:
        """Validate a DataFrame against structural and statistical edge cases."""
        errors: List[str] = []
        warnings: List[str] = []

        if df is None or not isinstance(df, pd.DataFrame):
            return ValidationReport(is_valid=False, errors=["Input is not a valid pandas DataFrame."])

        if df.shape[0] == 0:
            errors.append("Dataset contains 0 rows.")
        if df.shape[1] == 0:
            errors.append("Dataset contains 0 columns.")
        if errors:
            return ValidationReport(is_valid=False, errors=errors)

        _, sanitized = cls.deduplicate_columns(df)
        if sanitized:
            warnings.append(f"Duplicate column names detected and disambiguated: {sanitized}.")

        if df.shape[0] == 1:
            errors.append("Dataset contains only 1 sample; at least 2 samples are required for analysis.")
        elif df.shape[0] < 15:
            warnings.append(
                f"Very small sample size ({df.shape[0]} rows). Cross-validated and wrapper methods will be unreliable."
            )

        if df.shape[0] > max_rows:
            warnings.append(f"Dataset has {df.shape[0]:,} rows, exceeding the recommended limit ({max_rows:,}).")
        if df.shape[1] > max_features:
            warnings.append(f"Dataset has {df.shape[1]:,} columns, exceeding the recommended limit ({max_features:,}).")

        if df.isna().all().all():
            errors.append("All values in the dataset are missing (NaN).")

        excluded = set(excluded_cols or [])
        target_list: List[str] = []
        if isinstance(target_col, list):
            target_list = list(target_col)
        elif isinstance(target_col, str) and target_col:
            target_list = [target_col]

        for tcol in target_list:
            if tcol not in df.columns:
                errors.append(f"Selected target column '{tcol}' does not exist in the dataset.")
            elif tcol in excluded:
                errors.append(f"Target column '{tcol}' cannot also be in the excluded columns list.")
            else:
                non_null_target = df[tcol].dropna()
                if len(non_null_target) == 0:
                    errors.append(f"Target column '{tcol}' contains only missing values.")
                elif non_null_target.nunique() <= 1:
                    warnings.append(
                        f"Target column '{tcol}' has only 1 unique value; supervised feature selection is impossible."
                    )
                if df[tcol].isna().any():
                    warnings.append(
                        f"Target column '{tcol}' has {int(df[tcol].isna().sum())} missing values; those rows must be dropped before supervised selection."
                    )

        feature_cols = [c for c in df.columns if c not in excluded and c not in set(target_list)]
        if len(feature_cols) == 0:
            errors.append("No eligible feature columns remain after excluding target and excluded columns.")
        elif len(feature_cols) == 1:
            warnings.append("Only 1 eligible feature column remains; subset reduction is not applicable.")

        # Check infinite values in numeric columns
        num_df = df[feature_cols].select_dtypes(include=[np.number]) if feature_cols else pd.DataFrame()
        if not num_df.empty and np.isinf(num_df.to_numpy(dtype=float, copy=False)).any():
            warnings.append("Infinite values (+/-inf) detected in numerical features; they will be converted to NaN and imputed.")

        return ValidationReport(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            sanitized_columns=sanitized,
        )

    @classmethod
    def validate_k(cls, k: Optional[int], n_available_features: int) -> Tuple[int, Optional[str]]:
        """Validate requested number of features k and clamp or raise as appropriate."""
        if n_available_features <= 0:
            raise ValidationError("No available features to select from.")
        if k is None:
            return max(1, min(n_available_features, int(np.ceil(n_available_features * 0.5)))), None
        if not isinstance(k, (int, np.integer)):
            raise ValidationError(f"Requested feature count k must be an integer, got {type(k).__name__}.")
        k_int = int(k)
        if k_int <= 0:
            raise ValidationError(f"Requested feature count k must be >= 1, got {k_int}.")
        if k_int > n_available_features:
            warning = (
                f"Requested k={k_int} exceeds available features ({n_available_features}); clamped to {n_available_features}."
            )
            return n_available_features, warning
        return k_int, None
