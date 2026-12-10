"""Educational Gender Classification model using users.csv.

ETHICS, PRIVACY & FAIRNESS NOTICE:
- This module is strictly for educational demonstration of multi-class
  classification, stratified splitting, and evaluation metrics.
- Personal identifiers (`code`, `name`) are intentionally excluded.
- Using demographic/employment attributes (`age`, `company`) to infer gender
  is neither accurate nor appropriate for real-world decision-making.
- Individual user gender predictions MUST NOT be exposed in any public-facing API
  or UI.

Usage (from repository root):
    python -m src.train_classification
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    build_tabular_preprocessor,
    load_dataset,
    prepare_train_test_split,
    remove_duplicates,
    resolve_dataset_path,
    validate_numeric_bounds,
)

REQUIRED_USER_COLUMNS = ["code", "company", "name", "gender", "age"]

# Intentionally exclude `code` (ID) and `name` (personal identifier).
FEATURE_COLUMNS = ["age", "company"]
TARGET_COLUMN = "gender"

NUMERIC_FEATURES = ["age"]
CATEGORICAL_FEATURES = ["company"]

ETHICAL_LIMITATIONS = (
    "Educational-only model: age and company are weak, non-causal proxies for "
    "gender (including the 'none' category). Do not deploy for real-world "
    "gender inference or expose individual predictions publicly."
)


def build_classification_pipeline(estimator: Any) -> Pipeline:
    """Build a preprocessing + classification Pipeline for users.csv."""
    preprocessor = build_tabular_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        scale_numeric=True,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def evaluate_classification_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    """Compute accuracy, weighted/macro precision, recall, F1, and confusion matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def run_classification_training(
    users_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate educational gender classification models."""
    csv_path = resolve_dataset_path(
        "users.csv",
        env_var="USERS_CSV_PATH",
        explicit_path=users_path,
    )
    df = load_dataset(
        csv_path,
        required_columns=REQUIRED_USER_COLUMNS,
        dataset_name="users.csv",
    )

    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    df, dup_removed = remove_duplicates(df)
    df, invalid_removed = validate_numeric_bounds(
        df,
        bounds={"age": (1, 120)},
    )

    class_counts = df[TARGET_COLUMN].value_counts().to_dict()
    class_proportions = {
        str(k): round(float(v) / len(df), 4) for k, v in class_counts.items()
    }
    labels = sorted(str(lbl) for lbl in df[TARGET_COLUMN].unique())

    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df,
        feature_columns=FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        test_size=0.2,
        random_state=random_state,
        stratify=True,
    )

    candidate_models: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, estimator in candidate_models.items():
        pipe = build_classification_pipeline(estimator)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = evaluate_classification_predictions(
            y_test, preds, labels=labels
        )

    best_model = max(results, key=lambda k: results[k]["f1_weighted"])

    return {
        "dataset_path": str(csv_path),
        "rows_loaded": int(len(df)),
        "duplicates_removed": int(dup_removed),
        "invalid_rows_removed": int(invalid_removed),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "class_proportions": class_proportions,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "model_metrics": results,
        "best_model": best_model,
        "ethical_notice": ETHICAL_LIMITATIONS,
    }


def main() -> None:
    """CLI entrypoint for educational gender classification verification."""
    summary = run_classification_training()
    print("=== Educational Gender Classification Summary ===")
    print(f"Dataset: {summary['dataset_path']} ({summary['rows_loaded']} rows)")
    print(f"Class distribution: {summary['class_distribution']}")
    print(f"Class proportions: {summary['class_proportions']}")
    print(f"Train/Test split (stratified): {summary['train_rows']} / {summary['test_rows']}")
    print("\nModel Comparison (Test Set):")
    for model_name, m in summary["model_metrics"].items():
        print(
            f"  - {model_name}: Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision_weighted']:.4f}, "
            f"Recall={m['recall_weighted']:.4f}, "
            f"F1(weighted)={m['f1_weighted']:.4f}"
        )
    print(f"\nTop model on test F1(weighted): {summary['best_model']}")
    print(f"Notice: {summary['ethical_notice']}")


if __name__ == "__main__":
    main()
