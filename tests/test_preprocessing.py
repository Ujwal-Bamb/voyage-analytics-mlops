"""Unit tests for src/preprocessing.py using small synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    DateFeatureExtractor,
    build_tabular_preprocessor,
    load_dataset,
    prepare_group_train_test_split,
    prepare_train_test_split,
    remove_duplicates,
    summarize_missing_values,
    validate_numeric_bounds,
    validate_required_columns,
)


def test_load_dataset_and_validate_columns(tmp_path):
    csv_path = tmp_path / "sample.csv"
    df_in = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df_in.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path, required_columns=["a", "b"], dataset_name="sample")
    assert loaded.shape == (2, 2)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_required_columns(loaded, ["a", "b", "missing_col"], dataset_name="sample")


def test_missing_duplicates_and_numeric_bounds():
    df = pd.DataFrame(
        {
            "price": [100.0, 100.0, -5.0, np.nan],
            "city": ["A", "A", "B", "C"],
        }
    )
    summary = summarize_missing_values(df)
    assert summary.loc["price", "missing_count"] == 1

    deduped, removed_dups = remove_duplicates(df)
    assert removed_dups == 1
    assert len(deduped) == 3

    bounded, removed_bounds = validate_numeric_bounds(deduped, {"price": (0.01, None)})
    assert removed_bounds == 2  # -5.0 and NaN
    assert len(bounded) == 1
    assert bounded["price"].iloc[0] == 100.0


def test_date_feature_extractor():
    df = pd.DataFrame({"date": ["09/26/2019", "12/15/2026"], "other": [1, 2]})
    transformed = DateFeatureExtractor(date_col="date", drop_original=True).transform(df)
    assert "date" not in transformed.columns
    for col in ["travel_year", "travel_month", "travel_dayofweek", "travel_quarter", "is_weekend"]:
        assert col in transformed.columns
    assert transformed.loc[0, "travel_year"] == 2019
    assert transformed.loc[0, "travel_month"] == 9


def test_tabular_preprocessor_consistency_and_unknown_categories():
    train_df = pd.DataFrame(
        {
            "num": [10.0, 20.0, np.nan, 40.0],
            "cat": ["A", "B", "A", None],
        }
    )
    test_df = pd.DataFrame(
        {
            "num": [np.nan, 30.0],
            "cat": ["UNSEEN_CITY", "B"],
        }
    )

    preprocessor = build_tabular_preprocessor(["num"], ["cat"], scale_numeric=True)
    X_train_t = preprocessor.fit_transform(train_df)
    X_test_t = preprocessor.transform(test_df)

    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()


def test_prepare_train_test_split_prevents_target_leakage():
    df = pd.DataFrame(
        {
            "feat1": [1, 2, 3, 4, 5, 6],
            "feat2": ["a", "b", "a", "b", "a", "b"],
            "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    with pytest.raises(ValueError, match="must not be included"):
        prepare_train_test_split(df, ["feat1", "price"], target_column="price")

    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df, ["feat1", "feat2"], target_column="price", test_size=0.33, random_state=42
    )
    assert "price" not in X_train.columns
    assert len(X_train) + len(X_test) == len(df)


def test_prepare_group_train_test_split_keeps_groups_disjoint():
    df = pd.DataFrame(
        {
            "travelCode": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "feat1": list(range(10)),
            "price": [100.0 + i for i in range(10)],
        }
    )
    X_tr, X_te, y_tr, y_te, g_tr, g_te = prepare_group_train_test_split(
        df, ["feat1"], target_column="price", group_column="travelCode", test_size=0.2, random_state=42
    )
    assert set(g_tr).isdisjoint(set(g_te))
    assert "travelCode" not in X_tr.columns
    assert len(X_tr) + len(X_te) == len(df)
