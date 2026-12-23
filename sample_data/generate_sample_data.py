"""Generates deterministic benchmark datasets for classification, regression, and unsupervised mode."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd


def generate_classification_dataset(
    n_samples: int = 400,
    random_state: int = 42,
    include_leakage: bool = False,
) -> pd.DataFrame:
    """
    Generate a realistic binary classification dataset containing:
    - 4 informative numerical features (linear + nonlinear)
    - 2 redundant collinear copies
    - 4 pure noise numerical features
    - 1 constant feature
    - 2 categorical features (1 informative, 1 noise)
    - 1 boolean feature
    - 1 ID column
    - Controlled missing values (~3%)
    """
    rng = np.random.default_rng(random_state)
    x_sig1 = rng.normal(0, 1.0, n_samples)
    x_sig2 = rng.normal(0, 1.5, n_samples)
    x_sig3 = rng.uniform(-2.0, 2.0, n_samples)
    x_sig4 = rng.normal(5.0, 2.0, n_samples)

    # Nonlinear + linear log-odds
    cat_region = rng.choice(["North", "South", "East", "West"], size=n_samples, p=[0.35, 0.25, 0.25, 0.15])
    cat_effect = np.where(cat_region == "North", 0.9, np.where(cat_region == "West", -0.8, 0.0))
    is_vip = rng.choice([True, False], size=n_samples, p=[0.3, 0.7])

    logits = (
        1.4 * x_sig1
        - 1.1 * x_sig2
        + 0.8 * (x_sig3 ** 2 - 1.3)
        + 0.5 * (x_sig4 - 5.0)
        + cat_effect
        + np.where(is_vip, 0.7, -0.2)
        + rng.normal(0, 0.6, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logits))
    target = (prob >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST_{i:05d}" for i in range(n_samples)],
            "income_index": x_sig1,
            "debt_ratio": x_sig2,
            "engagement_curve": x_sig3,
            "tenure_score": x_sig4,
            "income_index_copy": x_sig1 * 0.98 + rng.normal(0, 0.08, n_samples),
            "debt_ratio_copy": x_sig2 * 0.96 + rng.normal(0, 0.12, n_samples),
            "noise_1": rng.normal(0, 1.0, n_samples),
            "noise_2": rng.normal(10, 5.0, n_samples),
            "noise_3": rng.uniform(0, 100, n_samples),
            "noise_4": rng.exponential(2.0, n_samples),
            "constant_flag": np.ones(n_samples, dtype=float),
            "region": cat_region,
            "noise_category": rng.choice(["A", "B", "C"], size=n_samples),
            "is_vip": is_vip,
            "target": target,
        }
    )

    if include_leakage:
        df["post_outcome_leak"] = target * 10.0 + rng.normal(0, 0.01, n_samples)

    # Inject controlled missing values in 2 features
    miss_idx1 = rng.choice(n_samples, size=int(0.04 * n_samples), replace=False)
    miss_idx2 = rng.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    df.loc[miss_idx1, "tenure_score"] = np.nan
    df.loc[miss_idx2, "region"] = np.nan
    return df


def generate_regression_dataset(n_samples: int = 400, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a realistic continuous regression dataset containing:
    - 4 informative predictors (3 linear, 1 nonlinear monotonic)
    - 2 highly correlated redundant predictors
    - 4 noise predictors
    - 1 constant predictor
    - 1 categorical predictor
    - Controlled missing values and mild outliers
    """
    rng = np.random.default_rng(random_state)
    f1 = rng.normal(10.0, 2.5, n_samples)
    f2 = rng.normal(50.0, 10.0, n_samples)
    f3 = rng.uniform(1.0, 10.0, n_samples)
    f4 = rng.normal(0.0, 1.0, n_samples)
    segment = rng.choice(["Standard", "Premium", "Enterprise"], size=n_samples, p=[0.5, 0.3, 0.2])
    seg_bonus = np.where(segment == "Enterprise", 18.0, np.where(segment == "Premium", 8.0, 0.0))

    target = (
        4.5 * f1
        - 1.2 * f2
        + 12.0 * np.log1p(f3)
        + 6.0 * (f4 ** 2)
        + seg_bonus
        + rng.normal(0, 3.5, n_samples)
    )

    df = pd.DataFrame(
        {
            "area_score": f1,
            "cost_factor": f2,
            "log_usage": f3,
            "nonlinear_index": f4,
            "area_score_redundant": f1 * 1.03 + rng.normal(0, 0.15, n_samples),
            "cost_factor_redundant": f2 * 0.97 + rng.normal(0, 0.5, n_samples),
            "noise_a": rng.normal(0, 1, n_samples),
            "noise_b": rng.normal(0, 10, n_samples),
            "noise_c": rng.uniform(-5, 5, n_samples),
            "noise_d": rng.normal(100, 15, n_samples),
            "zero_var_col": np.full(n_samples, 7.0),
            "segment": segment,
            "price": np.round(target, 3),
        }
    )

    miss_idx = rng.choice(n_samples, size=int(0.04 * n_samples), replace=False)
    df.loc[miss_idx, "cost_factor"] = np.nan
    return df


def generate_unsupervised_dataset(n_samples: int = 250, random_state: int = 42) -> pd.DataFrame:
    """Generate an unlabeled dataset with correlated feature clusters and constant columns."""
    rng = np.random.default_rng(random_state)
    lat1 = rng.normal(0, 2.0, n_samples)
    lat2 = rng.normal(5, 1.5, n_samples)
    lat3 = rng.uniform(-3, 3, n_samples)
    return pd.DataFrame(
        {
            "sensor_a1": lat1,
            "sensor_a2": lat1 * 0.95 + rng.normal(0, 0.1, n_samples),
            "sensor_b1": lat2,
            "sensor_b2": lat2 * 0.92 + rng.normal(0, 0.15, n_samples),
            "sensor_c1": lat3,
            "independent_noise": rng.normal(0, 0.5, n_samples),
            "const_sensor": np.zeros(n_samples),
        }
    )


def save_all_sample_datasets(output_dir: str | None = None) -> Dict[str, str]:
    """Save CSV sample datasets to disk and return file paths."""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "classification": os.path.join(output_dir, "sample_classification.csv"),
        "regression": os.path.join(output_dir, "sample_regression.csv"),
        "unsupervised": os.path.join(output_dir, "sample_unsupervised.csv"),
    }
    generate_classification_dataset().to_csv(paths["classification"], index=False)
    generate_regression_dataset().to_csv(paths["regression"], index=False)
    generate_unsupervised_dataset().to_csv(paths["unsupervised"], index=False)
    return paths


if __name__ == "__main__":
    saved = save_all_sample_datasets()
    for name, path in saved.items():
        print(f"Saved {name}: {path}")
