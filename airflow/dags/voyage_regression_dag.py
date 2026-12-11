"""Apache Airflow DAG for Voyage Analytics Flight Price Regression.

Orchestrates:
    validate_data -> preprocess_data -> train_regression_model ->
    evaluate_model -> check_model_quality -> save_model_artifact

Reuses production functions from src/ without duplicating ML logic.
XCom passes only lightweight metadata (paths and scalar metrics).
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator

_dag_path = Path(__file__).resolve()
REPO_ROOT = (
    _dag_path.parents[1]
    if (_dag_path.parents[1] / "src").is_dir()
    else _dag_path.parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOGGER = logging.getLogger(__name__)

# Documented quality gate thresholds (must beat linear baseline R2~0.92, RMSE~103)
MIN_ACCEPTABLE_R2 = float(os.getenv("MIN_MODEL_R2", "0.90"))
MAX_ACCEPTABLE_RMSE = float(os.getenv("MAX_MODEL_RMSE", "100.0"))
STAGING_ARTIFACT_PATH = REPO_ROOT / "api" / "artifacts" / "staging_flight_price_pipeline.pkl"
PROD_ARTIFACT_PATH = REPO_ROOT / "api" / "artifacts" / "flight_price_pipeline.pkl"


def validate_data_task(**context: Any) -> dict[str, Any]:
    """Verify flights.csv exists, matches required schema, and has valid rows."""
    from src.preprocessing import load_dataset, resolve_dataset_path
    from src.train_regression import REQUIRED_FLIGHT_COLUMNS

    csv_path = resolve_dataset_path("flights.csv", env_var="FLIGHTS_CSV_PATH")
    df = load_dataset(
        csv_path,
        required_columns=REQUIRED_FLIGHT_COLUMNS,
        dataset_name="flights.csv",
    )
    if df["price"].isna().all():
        raise ValueError("All target 'price' values are null.")

    LOGGER.info("Validated flights.csv at %s (%d rows).", csv_path, len(df))
    return {"dataset_path": str(csv_path), "row_count": int(len(df))}


def preprocess_data_task(**context: Any) -> dict[str, Any]:
    """Verify data cleaning and numeric bounds using src.preprocessing."""
    from src.preprocessing import load_dataset, validate_numeric_bounds
    from src.train_regression import REQUIRED_FLIGHT_COLUMNS

    ti = context["ti"]
    validation_info = ti.xcom_pull(task_ids="validate_data")
    df = load_dataset(
        validation_info["dataset_path"],
        required_columns=REQUIRED_FLIGHT_COLUMNS,
        dataset_name="flights.csv",
    )
    cleaned_df, invalid_removed = validate_numeric_bounds(
        df,
        bounds={"price": (0.01, None), "time": (0.01, None), "distance": (0.01, None)},
    )
    if cleaned_df.empty:
        raise ValueError("No valid rows remained after numeric bounds validation.")

    LOGGER.info(
        "Preprocessing check passed: %d valid rows (%d invalid removed).",
        len(cleaned_df),
        invalid_removed,
    )
    return {
        "dataset_path": validation_info["dataset_path"],
        "valid_rows": int(len(cleaned_df)),
        "invalid_removed": int(invalid_removed),
    }


def train_regression_model_task(**context: Any) -> dict[str, Any]:
    """Train regression models and write candidate pipeline to staging path."""
    from src.train_regression import run_regression_training

    ti = context["ti"]
    prep_info = ti.xcom_pull(task_ids="preprocess_data")
    summary = run_regression_training(
        flights_path=prep_info["dataset_path"],
        artifact_path=STAGING_ARTIFACT_PATH,
    )
    LOGGER.info("Trained candidate best model: %s", summary["best_model"])
    return {
        "best_model": summary["best_model"],
        "best_metrics": summary["best_metrics"],
        "cv_rmse_mean": summary["cv_rmse_mean"],
        "staging_artifact_path": summary["artifact_path"],
    }


def evaluate_model_task(**context: Any) -> dict[str, Any]:
    """Log and forward evaluation metrics for the candidate model."""
    ti = context["ti"]
    train_info = ti.xcom_pull(task_ids="train_regression_model")
    metrics = train_info["best_metrics"]
    LOGGER.info(
        "Candidate %s -> MAE=%.4f, RMSE=%.4f, R2=%.4f",
        train_info["best_model"],
        metrics["mae"],
        metrics["rmse"],
        metrics["r2"],
    )
    return train_info


def check_model_quality_task(**context: Any) -> dict[str, Any]:
    """Enforce quality gate before promoting candidate pipeline to production path."""
    ti = context["ti"]
    eval_info = ti.xcom_pull(task_ids="evaluate_model")
    metrics = eval_info["best_metrics"]
    r2 = float(metrics["r2"])
    rmse = float(metrics["rmse"])

    if r2 < MIN_ACCEPTABLE_R2 or rmse > MAX_ACCEPTABLE_RMSE:
        raise ValueError(
            f"Model quality gate failed: R2={r2:.4f} (min {MIN_ACCEPTABLE_R2}), "
            f"RMSE={rmse:.4f} (max {MAX_ACCEPTABLE_RMSE}). Production artifact preserved."
        )

    LOGGER.info("Model quality gate passed (R2=%.4f, RMSE=%.4f).", r2, rmse)
    return eval_info


def save_model_artifact_task(**context: Any) -> str:
    """Promote approved staging pipeline to the production Flask API artifact path."""
    ti = context["ti"]
    approved_info = ti.xcom_pull(task_ids="check_model_quality")
    staging_path = Path(approved_info["staging_artifact_path"])
    if not staging_path.is_file():
        raise FileNotFoundError(f"Staging artifact missing at {staging_path}")

    PROD_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(staging_path, PROD_ARTIFACT_PATH)
    LOGGER.info("Promoted approved model artifact to %s", PROD_ARTIFACT_PATH)
    return str(PROD_ARTIFACT_PATH)


default_args = {
    "owner": "voyage-analytics",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="voyage_flight_price_regression",
    description="Automated data validation, training, evaluation, quality gate, and artifact promotion for Flight Price Regression.",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule=os.getenv("VOYAGE_AIRFLOW_SCHEDULE") or None,
    catchup=False,
    tags=["voyage-analytics", "regression", "mlops"],
) as dag:
    validate_data = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data_task,
    )
    preprocess_data = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data_task,
    )
    train_regression_model = PythonOperator(
        task_id="train_regression_model",
        python_callable=train_regression_model_task,
    )
    evaluate_model = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model_task,
    )
    check_model_quality = PythonOperator(
        task_id="check_model_quality",
        python_callable=check_model_quality_task,
    )
    save_model_artifact = PythonOperator(
        task_id="save_model_artifact",
        python_callable=save_model_artifact_task,
    )

    (
        validate_data
        >> preprocess_data
        >> train_regression_model
        >> evaluate_model
        >> check_model_quality
        >> save_model_artifact
    )
