"""MLflow experiment tracking and model registration for Flight Price Regression.

Reuses the production regression workflow in src/train_regression.py without
duplicating training logic, logs parameters/metrics/artifacts to MLflow,
registers the selected model when supported by the tracking backend, and
preserves the trusted joblib pipeline at api/artifacts/flight_price_pipeline.pkl.

Usage (from repository root):
    python -m mlflow_tracking.train_and_register_price_model
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_regression import run_regression_training


def get_mlflow_config() -> dict[str, str]:
    """Read MLflow tracking configuration from environment variables."""
    default_db = (REPO_ROOT / "mlflow.db").resolve().as_posix()
    return {
        "tracking_uri": os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{default_db}"),
        "experiment_name": os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "voyage_flight_price_regression"
        ),
        "registered_model_name": os.getenv(
            "MLFLOW_REGISTERED_MODEL_NAME", "voyage_flight_price_model"
        ),
    }


def run_mlflow_tracking(
    flights_path: str | Path | None = None,
    artifact_path: str | Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run regression training and log experiments, artifacts, and model version to MLflow."""
    cfg = get_mlflow_config()
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    summary = run_regression_training(
        flights_path=flights_path,
        artifact_path=artifact_path,
        random_state=random_state,
    )

    saved_pipeline_path = Path(summary["artifact_path"])
    best_pipeline = joblib.load(saved_pipeline_path)

    registration_status = "not_attempted"
    registered_version: str | None = None

    with mlflow.start_run(run_name=f"selected_{summary['best_model']}") as parent_run:
        mlflow.log_params(
            {
                "best_model": summary["best_model"],
                "train_rows": summary["train_rows"],
                "test_rows": summary["test_rows"],
                "split_strategy": summary.get("split_strategy", "GroupShuffleSplit"),
                "group_overlap_count": summary.get("group_overlap_count", 0),
                "random_state": random_state,
                "selection_metric": "rmse",
            }
        )

        best_metrics = summary["best_metrics"]
        mlflow.log_metrics(
            {
                "mae": best_metrics["mae"],
                "mse": best_metrics["mse"],
                "rmse": best_metrics["rmse"],
                "r2": best_metrics["r2"],
                "cv_rmse_sample": summary["cv_rmse_mean"],
            }
        )

        # Log each candidate model as a nested comparison run
        for model_name, m in summary["model_metrics"].items():
            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_param("model_name", model_name)
                mlflow.log_metrics(
                    {
                        "mae": m["mae"],
                        "mse": m["mse"],
                        "rmse": m["rmse"],
                        "r2": m["r2"],
                    }
                )

        # Log evaluation summary, feature importances, and trusted joblib artifact
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            eval_file = tmp / "evaluation_results.json"
            eval_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(eval_file), artifact_path="reports")

            if summary["top_features"]:
                feat_file = tmp / "top_features.csv"
                pd.DataFrame(
                    summary["top_features"], columns=["feature", "importance"]
                ).to_csv(feat_file, index=False)
                mlflow.log_artifact(str(feat_file), artifact_path="reports")

        mlflow.log_artifact(str(saved_pipeline_path), artifact_path="api_pipeline")

        # Log MLflow sklearn model & attempt registration if backend supports registry
        model_info = mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="flight_price_model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
                "src.preprocessing.DateFeatureExtractor",
            ],
        )
        try:
            mv = mlflow.register_model(
                model_uri=model_info.model_uri,
                name=cfg["registered_model_name"],
            )
            registration_status = "registered"
            registered_version = str(mv.version)
        except Exception as exc:
            registration_status = f"unsupported_or_skipped: {exc}"

        run_id = parent_run.info.run_id
        experiment_id = parent_run.info.experiment_id

    return {
        "tracking_uri": cfg["tracking_uri"],
        "experiment_name": cfg["experiment_name"],
        "experiment_id": experiment_id,
        "run_id": run_id,
        "best_model": summary["best_model"],
        "best_metrics": best_metrics,
        "artifact_path": str(saved_pipeline_path),
        "registration_status": registration_status,
        "registered_model_name": cfg["registered_model_name"],
        "registered_version": registered_version,
    }


def main() -> None:
    """CLI entrypoint for MLflow-tracked flight price regression training."""
    result = run_mlflow_tracking()
    print("=== MLflow Tracking & Registration Summary ===")
    print(f"Tracking URI:     {result['tracking_uri']}")
    print(f"Experiment:       {result['experiment_name']} (ID: {result['experiment_id']})")
    print(f"Parent Run ID:    {result['run_id']}")
    print(f"Selected Model:   {result['best_model']}")
    print(f"Best Metrics:     {result['best_metrics']}")
    print(f"API Pipeline:     {result['artifact_path']}")
    print(
        f"Registry Status:  {result['registration_status']} "
        f"(name={result['registered_model_name']}, version={result['registered_version']})"
    )


if __name__ == "__main__":
    main()
