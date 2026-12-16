# Apache Airflow Workflow Orchestration Documentation

## DAG Architecture (`airflow/dags/voyage_regression_dag.py`)
- **DAG ID:** `voyage_flight_price_regression`
- **Schedule:** Manual (`None` by default, configurable via `VOYAGE_AIRFLOW_SCHEDULE`) with `catchup=False`, `retries=2`, and `retry_delay=5 minutes`.

## Task Sequence & Dependencies
```text
validate_data >> preprocess_data >> train_regression_model >> evaluate_model >> check_model_quality >> save_model_artifact
```
1. **`validate_data`:** Resolves `flights.csv` and verifies required columns and non-null targets.
2. **`preprocess_data`:** Runs numeric bounds validation via `src/preprocessing.py`.
3. **`train_regression_model`:** Calls `run_regression_training()` from `src/train_regression.py` and writes the candidate pipeline to `api/artifacts/staging_flight_price_pipeline.pkl`.
4. **`evaluate_model`:** Logs MAE, RMSE, and R² metrics.
5. **`check_model_quality`:** Enforces `R2 >= MIN_MODEL_R2` (0.90) and `RMSE <= MAX_MODEL_RMSE` (100.0). Fails before overwriting production if unacceptable.
6. **`save_model_artifact`:** Copies the approved staging artifact to `api/artifacts/flight_price_pipeline.pkl`.

## XCom Design
Only lightweight metadata (dataset path, row counts, scalar metrics, and staging path) is passed through XCom—never DataFrames or model objects.


---

## Visual Evidence & Screenshots

### Airflow DAG Execution
![Airflow DAG Success](screenshots/airflow-dag-success.png)
*Figure 1: `voyage_flight_price_regression` DAG in the Apache Airflow UI showing successful task execution.*
