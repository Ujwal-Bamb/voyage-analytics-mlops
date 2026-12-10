# Voyage Analytics — MLOps Technical Implementation and Evidence

*(Copy-ready content for the course Google Doc. Replace each `[INSERT ACTUAL SCREENSHOT: ...]` placeholder with a genuine screenshot captured from the running tool.)*

---

## 1. Introduction
**Voyage Analytics: Integrating MLOps in Travel** is an end-to-end machine learning and MLOps capstone project built on three corporate travel datasets (`users.csv`, `flights.csv`, and `hotels.csv`). The project implements three ML workflows—Flight Price Regression, Gender Classification (educational only), and Hotel Recommendation—and operationalizes them using Flask, Streamlit, Pytest, MLflow, Docker, Kubernetes, Apache Airflow, and Jenkins.

## 2. Project Architecture Overview
- **Shared Core (`src/`):** `preprocessing.py`, `train_regression.py`, `train_classification.py`, and `recommendation.py`.
- **Single-Pipeline Serving:** Flight price preprocessing (`DateFeatureExtractor` + `ColumnTransformer`) is embedded inside `api/artifacts/flight_price_pipeline.pkl` so training and inference never diverge.
- **Serving & UI:** Flask REST API (`api/app.py`) serves flight price predictions; Streamlit (`streamlit_app/app.py`) serves interactive hotel recommendations and travel analytics.
- **MLOps Automation:** MLflow tracks experiments and registers model versions; Docker packages the API; Kubernetes scales it; Airflow orchestrates retraining with a quality gate; Jenkins automates CI/CD.

## 3. Flask REST API Implementation
- **Purpose:** Serve real-time flight ticket price predictions over HTTP/JSON.
- **Main Files:** `api/app.py`, `api/model_utils.py`, `api/schemas.py`.
- **Workflow:** `FlightPriceModelManager` loads `api/artifacts/flight_price_pipeline.pkl` once at startup. `GET /health` reports model readiness (`200` or `503`). `POST /predict` validates the 7 raw features via Pydantic (`FlightPredictionRequest`), runs `.predict()`, and returns `predicted_price` (`200`), validation errors (`422`), malformed JSON (`400`), or unavailable model (`503`).
- **Verification Status:** Tested locally (`pytest api/tests/ -v`: 3 passed; real-artifact `/health` → `200`, `/predict` → `200`, `1434.38`).

`[INSERT ACTUAL SCREENSHOT: Flask API running in terminal and GET /health returning 200 OK]`

*Explanation: Confirms the Flask server starts cleanly and loads the single complete regression pipeline.*

`[INSERT ACTUAL SCREENSHOT: POST /predict request and JSON response]`

*Explanation: Shows a valid 7-field flight JSON payload returning a numeric `predicted_price`.*

## 4. Streamlit Application
- **Purpose:** Provide an interactive UI for travel analytics and explainable hotel recommendations without exposing PII.
- **Main Files:** `streamlit_app/app.py`, `streamlit_app/recommender.py` (thin adapter calling `src/recommendation.py`).
- **Workflow:** Users select a non-identifying traveler profile (`Traveler Profile #01` or `New / Unseen Traveler (Cold Start)`), destination, max nightly price, stay duration, and Top-K. The app also visualizes hotel/destination insights, anonymized user cohort patterns, and flight route/price analytics.
- **Verification Status:** Tested locally (`compileall` passed; `recommender.py` adapter verified on real `hotels.csv` and `flights.csv`).

`[INSERT ACTUAL SCREENSHOT: Streamlit Home / Project Overview page]`

*Explanation: Shows the dataset metrics and overview navigation.*

`[INSERT ACTUAL SCREENSHOT: Streamlit Hotel Recommendations table with explanations]`

*Explanation: Demonstrates ranked hotel recommendations and transparent `Why Recommended` reasoning.*

`[INSERT ACTUAL SCREENSHOT: Streamlit Travel Analytics Dashboard]`

*Explanation: Displays interactive Plotly charts of top flight routes, cabin prices, and agency share.*

## 5. Docker Containerization
- **Purpose:** Package the Flask API and its dependencies into a portable, reproducible container image.
- **Main File:** `docker/Dockerfile` (`python:3.13-slim`, non-root `appuser`, Gunicorn on port `5001`).
- **Workflow:** Installs `requirements.txt` and `api/requirements.txt`, copies `src/` and `api/`, and starts `gunicorn --bind 0.0.0.0:5001 --workers 2 api.app:app`.
- **Verification Status:** Implemented and statically reviewed; runtime `docker build` pending because Docker Desktop daemon was not running on the local host.

`[INSERT ACTUAL SCREENSHOT: Docker build and running container health check]`

*Explanation: Demonstrates container image creation and live `/health` response from inside Docker (capture once Docker Desktop is started).*

## 6. Kubernetes Deployment and Scalability
- **Purpose:** Orchestrate high-availability API replicas, health checks, and horizontal scaling.
- **Main Files:** `k8s/deployment.yml` (`replicas: 2`, `/health` readiness/liveness probes, CPU/memory limits), `k8s/service.yml` (`ClusterIP` `80 -> 5001`).
- **Verification Status:** YAML syntax validated (`yaml.safe_load()`); live cluster deployment pending (no active cluster on `localhost:8080`).

`[INSERT ACTUAL SCREENSHOT: kubectl get deployments,pods,services and scaling output]`

*Explanation: Shows running API pods and replica scaling (capture on Minikube/kind/cloud cluster).*

## 7. Apache Airflow Workflow Orchestration
- **Purpose:** Automate end-to-end regression retraining with validation and a quality gate.
- **Main File:** `airflow/dags/voyage_regression_dag.py` (`voyage_flight_price_regression`).
- **Workflow:** `validate_data >> preprocess_data >> train_regression_model >> evaluate_model >> check_model_quality >> save_model_artifact`.
- **Verification Status:** Python syntax compiled (`compileall` passed); runtime DAG execution pending (Airflow not installed on Windows host).

`[INSERT ACTUAL SCREENSHOT: Airflow UI showing voyage_flight_price_regression DAG graph]`

*Explanation: Shows the 6-task dependency graph and quality-gate promotion flow (capture in Linux/Docker Airflow).*

## 8. Jenkins CI/CD
- **Purpose:** Automate code quality checks, pytest suites, Docker image builds, and optional Kubernetes deployment.
- **Main File:** `jenkins/Jenkinsfile`.
- **Workflow:** 6 declarative stages (`Checkout`, `Environment Setup`, `Code Quality`, `Automated Tests`, `Docker Build`, conditional `Deployment`).
- **Verification Status:** Underlying `compileall` and `pytest` stages verified locally; Jenkins controller execution pending.

`[INSERT ACTUAL SCREENSHOT: Jenkins Pipeline Stage View]`

*Explanation: Shows automated test execution and Docker build stages in Jenkins.*

## 9. MLflow Experiment Tracking and Model Versioning
- **Purpose:** Track experiments, compare regression models, log artifacts, and register model versions.
- **Main File:** `mlflow_tracking/train_and_register_price_model.py`.
- **Verification Status:** Runtime verified (`python -m mlflow_tracking.train_and_register_price_model` logged Experiment ID `1`, Run `d991e7d5d79045299b0edaf8619cf58b`, and registered `voyage_flight_price_model` Version `1`).

`[INSERT ACTUAL SCREENSHOT: MLflow UI Experiment Runs and Registered Model v1]`

*Explanation: Shows logged parameters, metrics (`RMSE=0.2235`, `R2=1.0000`), and registered model version.*

## 10. Testing and Verification
- `python -m pytest tests/ -v`: **8 passed** (preprocessing & training/recommendation unit tests).
- `python -m pytest api/tests/ -v`: **3 passed** (Flask `/health` and `/predict` validation/error tests).
- `python -m compileall -q src api streamlit_app mlflow_tracking airflow`: **Passed (exit 0)**.

## 11. Limitations and Pending Evidence
- Docker, Kubernetes, Airflow, and Jenkins runtime screenshots are pending infrastructure availability (Docker Desktop daemon, K8s cluster, Linux/Docker Airflow, Jenkins server).
- Gender classification is strictly educational (~38% accuracy) and excluded from serving.
- Hotel recommendation has 9 city-bound hotels and no explicit ratings.

## 12. Conclusion
Voyage Analytics demonstrates a complete, modular ML-to-MLOps architecture with verified core ML pipelines, automated tests, MLflow tracking/registry, Flask API serving, and an interactive Streamlit application.
