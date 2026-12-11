"""Reusable data loading, validation, and preprocessing utilities for Voyage Analytics."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GITHUB_DATA_BASE = (
    "https://raw.githubusercontent.com/Ujwal-Bamb/voyage-analytics-mlops/main/data"
)


def resolve_dataset_path(
    filename: str,
    env_var: str | None = None,
    explicit_path: str | Path | None = None,
    download_if_missing: bool = True,
) -> Path:
    """Resolve a dataset CSV path locally or download from GitHub if missing."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    if env_var and os.getenv(env_var):
        candidates.append(Path(os.environ[env_var]))
    if os.getenv("VOYAGE_DATA_DIR"):
        candidates.append(Path(os.environ["VOYAGE_DATA_DIR"]) / filename)

    candidates.extend(
        [
            REPO_ROOT / "data" / filename,
            Path.cwd() / "data" / filename,
            Path.cwd() / filename,
            REPO_ROOT.parent / filename,
            Path.cwd().parent / filename,
        ]
    )

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved

    if download_if_missing:
        base_url = os.getenv("GITHUB_RAW_DATA_BASE", DEFAULT_GITHUB_DATA_BASE).rstrip("/")
        url = f"{base_url}/{filename}"
        dest = (REPO_ROOT / "data" / filename).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(url, dest)
            if dest.is_file() and dest.stat().st_size > 0:
                return dest
        except Exception as exc:
            searched = ", ".join(str(c) for c in candidates)
            raise FileNotFoundError(
                f"Could not locate '{filename}' locally ({searched}) or download from '{url}': {exc}"
            ) from exc

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate dataset '{filename}'. Searched: {searched}"
    )


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    dataset_name: str = "dataset",
) -> None:
    """Ensure all required columns are present in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def load_dataset(
    path: str | Path,
    required_columns: Sequence[str] | None = None,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """Load a CSV dataset and optionally validate its required columns."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"{dataset_name} not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"{dataset_name} at {csv_path} is empty.")

    if required_columns is not None:
        validate_required_columns(df, required_columns, dataset_name=dataset_name)

    return df


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary DataFrame of missing counts and percentages."""
    null_counts = df.isna().sum()
    null_pct = (df.isna().mean() * 100).round(2)
    return pd.DataFrame({"missing_count": null_counts, "missing_pct": null_pct})


def remove_duplicates(
    df: pd.DataFrame,
    subset: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows and return (cleaned_df, removed_count)."""
    before = len(df)
    cleaned = df.drop_duplicates(subset=list(subset) if subset else None).copy()
    removed = before - len(cleaned)
    return cleaned, removed


def validate_numeric_bounds(
    df: pd.DataFrame,
    bounds: dict[str, tuple[float | None, float | None]],
) -> tuple[pd.DataFrame, int]:
    """Filter rows outside inclusive [min_val, max_val] bounds for numeric columns."""
    mask = pd.Series(True, index=df.index)
    for col, (min_val, max_val) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        mask &= series.notna()
        if min_val is not None:
            mask &= series >= min_val
        if max_val is not None:
            mask &= series <= max_val

    filtered = df.loc[mask].copy()
    removed = len(df) - len(filtered)
    return filtered, removed


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer that expands a date column into calendar features."""

    def __init__(self, date_col: str = "date", drop_original: bool = True) -> None:
        self.date_col = date_col
        self.drop_original = drop_original

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DateFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if self.date_col not in df.columns:
            raise ValueError(
                f"Expected date column '{self.date_col}' in input features."
            )

        parsed = pd.to_datetime(df[self.date_col], errors="coerce")
        df["travel_year"] = parsed.dt.year
        df["travel_month"] = parsed.dt.month
        df["travel_dayofweek"] = parsed.dt.dayofweek
        df["travel_quarter"] = parsed.dt.quarter
        df["is_weekend"] = parsed.dt.dayofweek.isin([5, 6]).astype(float)

        if self.drop_original:
            df = df.drop(columns=[self.date_col])
        return df


def build_tabular_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
    )


def prepare_train_test_split(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target cleanly, preventing target leakage."""
    if target_column in feature_columns:
        raise ValueError(
            f"Target column '{target_column}' must not be included in feature_columns."
        )

    validate_required_columns(
        df, [*feature_columns, target_column], dataset_name="modeling_data"
    )

    X = df[list(feature_columns)].copy()
    y = df[target_column].copy()
    stratify_arg = y if stratify else None

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )


def prepare_group_train_test_split(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    group_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split features and target by group so no group ID spans train and test."""
    if target_column in feature_columns:
        raise ValueError(
            f"Target column '{target_column}' must not be included in feature_columns."
        )
    if group_column in feature_columns:
        raise ValueError(
            f"Group identifier '{group_column}' must not be included in feature_columns."
        )

    validate_required_columns(
        df,
        [*feature_columns, target_column, group_column],
        dataset_name="modeling_data",
    )

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(df, df[target_column], groups=df[group_column])
    )

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    return (
        train_df[list(feature_columns)].copy(),
        test_df[list(feature_columns)].copy(),
        train_df[target_column].copy(),
        test_df[target_column].copy(),
        train_df[group_column].copy(),
        test_df[group_column].copy(),
    )
