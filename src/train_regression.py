"""Train, evaluate, tune, and persist the Flight Price Regression pipeline.

Usage (from repository root):
    python -m src.train_regression
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    REPO_ROOT,
    DateFeatureExtractor,
    build_tabular_preprocessor,
    load_dataset,
    prepare_group_train_test_split,
    remove_duplicates,
    resolve_dataset_path,
    summarize_missing_values,
    validate_numeric_bounds,
)

REQUIRED_FLIGHT_COLUMNS = [
    "travelCode",
    "userCode",
    "from",
    "to",
    "flightType",
    "price",
    "time",
    "distance",
    "agency",
    "date",
]

# Identifiers (travelCode, userCode) are excluded to prevent ID memorization.
RAW_FEATURE_COLUMNS = [
    "from",
    "to",
    "flightType",
    "time",
    "distance",
    "agency",
    "date",
]
TARGET_COLUMN = "price"

NUMERIC_MODEL_FEATURES = [
    "time",
    "distance",
    "travel_year",
    "travel_month",
    "travel_dayofweek",
    "travel_quarter",
    "is_weekend",
]
CATEGORICAL_MODEL_FEATURES = ["from", "to", "flightType", "agency"]


def build_flight_price_pipeline(estimator: Any) -> Pipeline:
    """Build a single end-to-end Pipeline from raw flight records to price."""
    preprocessor = build_tabular_preprocessor(
        numeric_features=NUMERIC_MODEL_FEATURES,
        categorical_features=CATEGORICAL_MODEL_FEATURES,
        scale_numeric=True,
    )
    return Pipeline(
        steps=[
            ("date_features", DateFeatureExtractor(date_col="date", drop_original=True)),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def evaluate_regression_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def extract_top_feature_importances(
    fitted_pipeline: Pipeline,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Extract top feature importances or absolute coefficients if available."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
    else:
        return []

    pairs = sorted(
        zip(feature_names, importances),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [(str(name), float(score)) for name, score in pairs[:top_n]]


def run_regression_training(
    flights_path: str | Path | None = None,
    artifact_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full flight price regression training and verification workflow."""
    csv_path = resolve_dataset_path(
        "flights.csv",
        env_var="FLIGHTS_CSV_PATH",
        explicit_path=flights_path,
    )
    df = load_dataset(
        csv_path,
        required_columns=REQUIRED_FLIGHT_COLUMNS,
        dataset_name="flights.csv",
    )

    missing_summary = summarize_missing_values(df)
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    df, dup_removed = remove_duplicates(df)
    df, invalid_removed = validate_numeric_bounds(
        df,
        bounds={
            "price": (0.01, None),
            "time": (0.01, None),
            "distance": (0.01, None),
        },
    )

    X_train, X_test, y_train, y_test, groups_train, groups_test = (
        prepare_group_train_test_split(
            df,
            feature_columns=RAW_FEATURE_COLUMNS,
            target_column=TARGET_COLUMN,
            group_column="travelCode",
            test_size=0.2,
            random_state=random_state,
        )
    )
    group_overlap_count = len(set(groups_train) & set(groups_test))
    if group_overlap_count != 0:
        raise RuntimeError(
            f"Group leakage detected: {group_overlap_count} travelCodes in both train and test."
        )

    candidate_models: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=10,
            random_state=random_state,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=30,
            max_depth=14,
            min_samples_leaf=10,
            n_jobs=1,
            random_state=random_state,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.5,
            random_state=random_state,
        ),
    }

    # Group-coherent 3-fold CV on training data only (never touching X_test)
    # Use complete travelCode groups up to ~40,000 rows for fast, leak-free CV & tuning
    unique_train_groups = groups_train.drop_duplicates().iloc[:20000]
    cv_mask = groups_train.isin(set(unique_train_groups))
    X_cv = X_train.loc[cv_mask]
    y_cv = y_train.loc[cv_mask]
    groups_cv = groups_train.loc[cv_mask]

    cv = GroupKFold(n_splits=3)
    cv_scores_by_model: dict[str, float] = {}
    results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidate_models.items():
        pipe = build_flight_price_pipeline(estimator)
        scores = cross_val_score(
            pipe,
            X_cv,
            y_cv,
            groups=groups_cv,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        cv_scores_by_model[name] = float(-scores.mean())
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

    # Select best baseline by GroupKFold CV RMSE (not test set!)
    best_name = min(cv_scores_by_model, key=lambda k: cv_scores_by_model[k])
    best_pipeline = fitted_pipelines[best_name]
    cv_rmse_mean = cv_scores_by_model[best_name]

    # Compact hyperparameter tuning using GroupKFold on training data only
    if best_name in {"DecisionTreeRegressor", "RandomForestRegressor", "GradientBoostingRegressor"}:
        param_distributions = {
            "DecisionTreeRegressor": {
                "model__max_depth": [10, 14, 18, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
            "RandomForestRegressor": {
                "model__n_estimators": [30, 50],
                "model__max_depth": [14, 20, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
            "GradientBoostingRegressor": {
                "model__n_estimators": [60, 100],
                "model__max_depth": [4, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        }[best_name]

        search = RandomizedSearchCV(
            estimator=build_flight_price_pipeline(candidate_models[best_name]),
            param_distributions=param_distributions,
            n_iter=4,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            random_state=random_state,
            n_jobs=1,
        )
        search.fit(X_cv, y_cv, groups=groups_cv)
        tuned_cv_rmse = float(-search.best_score_)

        # Refit tuned model on full training set and evaluate all models once on untouched test set
        tuned_pipe = build_flight_price_pipeline(search.best_estimator_.named_steps["model"])
        tuned_pipe.fit(X_train, y_train)
        fitted_pipelines[f"{best_name}_Tuned"] = tuned_pipe
        cv_scores_by_model[f"{best_name}_Tuned"] = tuned_cv_rmse

        if tuned_cv_rmse <= cv_rmse_mean:
            best_pipeline = tuned_pipe
            best_name = f"{best_name}_Tuned"
            cv_rmse_mean = tuned_cv_rmse

    # Evaluate once on the untouched group-based test set
    for name, pipe in fitted_pipelines.items():
        preds = pipe.predict(X_test)
        results[name] = evaluate_regression_predictions(y_test, preds)

    top_features = extract_top_feature_importances(best_pipeline, top_n=10)

    # Save complete preprocessing + model pipeline
    default_artifact = REPO_ROOT / "api" / "artifacts" / "flight_price_pipeline.pkl"
    out_path = Path(
        artifact_path
        or os.getenv("FLIGHT_PRICE_MODEL_PATH")
        or default_artifact
    )
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, out_path)

    # Reload and verify on an unseen test record
    reloaded_pipeline = joblib.load(out_path)
    sample_raw_record = X_test.iloc[[0]].copy()
    actual_price = float(y_test.iloc[0])
    predicted_price = float(reloaded_pipeline.predict(sample_raw_record)[0])

    return {
        "dataset_path": str(csv_path),
        "rows_loaded": int(len(df)),
        "duplicates_removed": int(dup_removed),
        "invalid_rows_removed": int(invalid_removed),
        "missing_total": int(missing_summary["missing_count"].sum()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split_strategy": "GroupShuffleSplit(group='travelCode', test_size=0.2)",
        "group_overlap_count": int(group_overlap_count),
        "cv_rmse_by_model": cv_scores_by_model,
        "model_metrics": results,
        "best_model": best_name,
        "best_metrics": results[best_name],
        "cv_rmse_mean": cv_rmse_mean,
        "top_features": top_features,
        "artifact_path": str(out_path),
        "reload_verification": {
            "sample_input": sample_raw_record.to_dict(orient="records")[0],
            "actual_price": actual_price,
            "predicted_price": predicted_price,
        },
    }


def main() -> None:
    """CLI entrypoint for flight price regression training."""
    summary = run_regression_training()
    print("=== Flight Price Regression Summary ===")
    print(f"Dataset: {summary['dataset_path']} ({summary['rows_loaded']} rows)")
    print(f"Train/Test split: {summary['train_rows']} / {summary['test_rows']}")
    print("\nModel Comparison (Test Set):")
    for model_name, metrics in summary["model_metrics"].items():
        print(
            f"  - {model_name}: MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}, R2={metrics['r2']:.4f}"
        )
    print(f"\nSelected Best Model: {summary['best_model']}")
    print(f"3-Fold CV RMSE (sample): {summary['cv_rmse_mean']:.2f}")
    print(f"Saved Artifact: {summary['artifact_path']}")
    rv = summary["reload_verification"]
    print(
        f"Reload Verification -> Actual: {rv['actual_price']:.2f}, "
        f"Predicted: {rv['predicted_price']:.2f}"
    )


if __name__ == "__main__":
    main()
