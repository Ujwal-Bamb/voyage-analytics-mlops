# MLflow Experiment Tracking & Model Versioning

## Overview
`mlflow_tracking/train_and_register_price_model.py` wraps the production regression training pipeline (`src/train_regression.py`) with MLflow tracking so every experiment run, metric, artifact, and model version is reproducible.

## Tracking vs. Artifact Storage vs. Registration vs. Deployment
- **Experiment Tracking:** Records parameters (`best_model`, `train_rows`, `test_rows`, `random_state`, `selection_metric`), metrics (`mae`, `mse`, `rmse`, `r2`, `cv_rmse_sample`), and nested candidate-model comparison runs.
- **Artifact Storage:** Stores `evaluation_results.json`, `top_features.csv`, the MLflow `flight_price_model` format, and the trusted `api/artifacts/flight_price_pipeline.pkl`.
- **Model Registration:** Registers the selected model under `MLFLOW_REGISTERED_MODEL_NAME` (default `voyage_flight_price_model`) when the configured backend supports the MLflow Model Registry (e.g., `sqlite:///mlflow.db` or a remote tracking server). File-only tracking URIs (`./mlruns`) do not support Model Registry and are handled gracefully.
- **Model Deployment:** The Flask API (`api/app.py`) loads `api/artifacts/flight_price_pipeline.pkl` directly via `joblib` so serving remains decoupled from MLflow runtime availability.

## Configuration
Controlled via environment variables:
- `MLFLOW_TRACKING_URI` (defaults to local SQLite `sqlite:///.../mlflow.db`)
- `MLFLOW_EXPERIMENT_NAME` (defaults to `voyage_flight_price_regression`)
- `MLFLOW_REGISTERED_MODEL_NAME` (defaults to `voyage_flight_price_model`)

## Running & Inspecting Results
```bash
python -m mlflow_tracking.train_and_register_price_model
mlflow ui --backend-store-uri sqlite:///mlflow.db
```


---

## Visual Evidence & Screenshots

### MLflow Run Metrics & Parameters
![MLflow Run Metrics](screenshots/mlflow-run-metrics.png)
*Figure 1: MLflow run `91663f20c89f4059ac2c7bca8d24e2a0` (`FINISHED`) showing logged parameters, `MAE = 0.0120`, `RMSE = 0.2235`, `R² = 0.9999996`, and `cv_rmse_sample = 0.5790`.*

### MLflow Model Artifacts & Registry
![MLflow Model Artifacts](screenshots/mlflow-model-artifacts.png)
*Figure 2: Saved model artifacts and registered `voyage_flight_price_model` version 3.*
