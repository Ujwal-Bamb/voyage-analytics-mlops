# Voyage Analytics — Project Status & Verification Summary

**GitHub Repository:** `https://github.com/Ujwal-Bamb/voyage-analytics-mlops.git` (branch `main`, commit `b13e06b`)

---

## 1. Completed

All planned code, notebooks, MLOps configurations, tests, and documentation have been implemented and pushed to GitHub (`50` tracked files):

- **Project Foundation & Data Audit:** `README.md`, `PROJECT_STATUS.md`, `.gitignore`, `.env.example`, `requirements.txt`, `data/README.md`.
- **Reusable ML Modules (`src/`):** `preprocessing.py` (including `GroupShuffleSplit`), `train_regression.py` (`GroupKFold` CV/tuning), `train_classification.py`, `recommendation.py`.
- **Three Capstone Notebooks (`notebooks/`):** `01_flight_price_regression.ipynb` (`101` cells), `02_gender_classification.ipynb` (`85` cells), `03_hotel_recommendation.ipynb` (`76` cells) — all updated with the finalized 581-word Project Summary and GitHub URL.
- **Flask REST API (`api/`):** `app.py`, `model_utils.py`, `schemas.py`, `requirements.txt`, `artifacts/README.md`, `tests/test_api.py`.
- **Streamlit Application (`streamlit_app/`):** `app.py`, `recommender.py`, `requirements.txt`, `artifacts/README.md`.
- **Automated Tests (`tests/`, `api/tests/`):** `test_preprocessing.py`, `test_training.py`, `test_api.py`.
- **MLflow Tracking (`mlflow_tracking/`):** `train_and_register_price_model.py`, `requirements.txt`.
- **MLOps Configurations (Static Configs Implemented):** `docker/Dockerfile`, `.dockerignore`, `k8s/deployment.yml`, `k8s/service.yml`, `airflow/dags/voyage_regression_dag.py`, `jenkins/Jenkinsfile`.
- **Technical & Presentation Documentation (`docs/`):** All 17 markdown documents covering architecture, workflows, API, Streamlit, MLOps tools, audit, screenshot checklist, Google Doc content, 25-slide outline, 40-minute speaking script, and submission checklist.

---

## 2. Tested Successfully

Only components that were genuinely executed and verified in this environment are listed below:

| Component | Verification Command / Method | Actual Verified Result |
| --- | --- | --- |
| **Flight Price Regression (Leakage-Safe)** | `python -m src.train_regression` | `GroupShuffleSplit(travelCode)` (`0` overlap); `GroupKFold` CV RMSE=`0.58`; untouched Test MAE=`0.0120`, RMSE=`0.2235`, R²=`1.0000`; saved `api/artifacts/flight_price_pipeline.pkl` (`4,725,379` bytes) |
| **Gender Classification (Educational)** | `python -m src.train_classification` | Stratified 80/20 split; `LogisticRegression` Test Accuracy=`0.3806`, F1(weighted)=`0.3488` |
| **Hotel Recommendation** | `python -m src.recommendation` | Temporal holdout (`300` users): Hit Rate@3=`0.3733` (`Precision@3=0.1244`), Hit Rate@5=`0.5600` |
| **All Three Notebooks** | `nbformat.validate()` + `nbconvert --execute` | `01` (`35/35` code cells), `02` (`28/28`), `03` (`24/24`) all valid and executed with embedded outputs |
| **Root Pytest Suite** | `python -m pytest tests/ -v` | **9 passed in 5.55s** |
| **API Pytest Suite** | `python -m pytest api/tests/ -v` | **3 passed in 5.98s** |
| **Flask API (Real Artifact)** | Flask test client `GET /health` & `POST /predict` | `/health` → `200` (`model_loaded: True`); `/predict` → `200` (`predicted_price: 1434.38`) |
| **Streamlit App (Live & Adapter)** | `streamlit run streamlit_app/app.py --server.headless true --server.port 8501` + adapter check | `/_stcore/health` returned **`200 ok`**; adapter returned ranked hotels on real `hotels.csv` & `flights.csv` |
| **MLflow Tracking & Registry** | `python -m mlflow_tracking.train_and_register_price_model` + live `mlflow ui` check | Experiment `voyage_flight_price_regression` (ID `1`), Run `91663f20c89f4059ac2c7bca8d24e2a0` (`FINISHED`, `GroupShuffleSplit` overlap=`0`, `GroupKFold` CV RMSE=`0.5790`, Test MAE=`0.0120`, MSE=`0.0499`, RMSE=`0.2235`, R²=`0.9999996`), Registered `voyage_flight_price_model` **v3** (v1 & v2 preserved); MLflow UI API returned `200` |
| **Docker Build & Container Run** | `docker build -f docker/Dockerfile -t voyage-analytics-api:latest .` + `docker run -d --name voyage-api -p 5001:5001 voyage-analytics-api:latest` | Image `voyage-analytics-api:latest` (pinned `scikit-learn==1.7.1`) built cleanly; container `voyage-api` running on `0.0.0.0:5001->5001/tcp` (Gunicorn 23.0.0, 2 workers); `GET /health` -> `200` (`model_loaded: true`); `POST /predict` -> `200` (`predicted_price: 1434.38`) |
| **Kubernetes Deployment (Docker Desktop)** | `kubectl apply -f k8s/deployment.yml -f k8s/service.yml` + `kubectl port-forward service/voyage-analytics-api-service 18080:80` | Cluster `docker-desktop` (`v1.34.1`); `deployment.apps/voyage-analytics-api` `2/2` READY (`0` restarts); `service/voyage-analytics-api-service` (`ClusterIP 10.110.51.121:80`, endpoints `10.1.0.8:5001,10.1.0.9:5001`); `GET /health` -> `200`; `POST /predict` -> `200` (`predicted_price: 1434.38`) |
| **Python Compilation & K8s YAML Syntax** | `python -m compileall -q src api streamlit_app mlflow_tracking airflow` + `yaml.safe_load()` | Both exited cleanly with code `0` |
| **GitHub Push** | `git push -u origin main` + `git ls-remote --heads origin` | `50` files pushed to `main` (`b13e06b1f7efe83d75a35f9364eb45f77b968c2a`) |

---

## 3. Pending

These items could **not** be runtime-tested in the current Windows host environment due to missing daemons/infrastructure, or require user action for final submission:

- **Apache Airflow DAG Execution:** Blocked — `apache-airflow` is not installed on the Windows host (requires Linux/Docker Airflow environment).
- **Jenkins Pipeline Execution:** Blocked — `jenkins` controller is not installed or running locally.
- **Capstone Submission Deliverables (User Actions):**
  - Capture live screenshots per `docs/screenshot_evidence_checklist.md` and paste into Google Doc (`docs/technical_implementation_and_screenshots.md`).
  - Upload the 3 notebooks to Google Drive (Viewer access) for Colab links.
  - Record and upload the presentation video (`docs/presentation_slides_outline.md`, `docs/presentation_script.md`).
