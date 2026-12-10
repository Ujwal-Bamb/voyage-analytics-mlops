# Voyage Analytics — Project Architecture

## 1. Project Objective
**Voyage Analytics: Integrating MLOps in Travel** builds and productionizes three machine learning workflows on corporate travel data while demonstrating end-to-end MLOps engineering (experiment tracking, REST API serving, interactive UI, containerization, orchestration, Kubernetes deployment, and CI/CD).

## 2. Datasets & Relationships
Source datasets (kept unmodified in the parent workspace directory, configured via environment variables):
- **`users.csv` (1,340 rows × 5 cols):** `code` (PK), `company`, `name` (PII — excluded from modeling), `gender` (`male`: 452, `female`: 448, `none`: 440), `age` (21–65).
- **`flights.csv` (271,888 rows × 10 cols):** `travelCode` (2 legs per trip, 135,944 unique), `userCode` (FK → `users.code`), `from`, `to`, `flightType`, `price`, `time`, `distance`, `agency`, `date`.
- **`hotels.csv` (40,552 rows × 8 cols):** `travelCode` (PK), `userCode` (FK → `users.code`), `name` (9 unique hotels), `place` (9 cities, 1-to-1 with `name`), `days` (1–4), `price` (nightly rate), `total` (`price * days`), `date`.

**Verified Cardinality:**
- `users.code` ↔ `flights.userCode`: One-to-Many (1,335 users matched; 5 without flights).
- `users.code` ↔ `hotels.userCode`: One-to-Many (1,310 users matched; 30 without hotels).
- `flights.travelCode` ↔ `hotels.travelCode`: Many-to-One (40,552 matched trips; 95,392 flight trips without hotels).

## 3. System Components & Data Flows
1. **Shared Preprocessing (`src/preprocessing.py`):** Portable dataset resolution, schema validation, numeric bounds checks, `DateFeatureExtractor`, `ColumnTransformer`, and leak-free train/test splitting.
2. **Model Training (`src/train_regression.py`, `src/train_classification.py`, `src/recommendation.py`):** Reusable ML modules separate from notebook experimentation (`notebooks/`).
3. **Experiment Tracking (`mlflow_tracking/train_and_register_price_model.py`):** Wraps `run_regression_training()` to log parameters, metrics, artifacts, and register `voyage_flight_price_model` v1 in SQLite MLflow (`mlflow.db`), while persisting `api/artifacts/flight_price_pipeline.pkl`.
4. **Serving & UI (`api/` & `streamlit_app/`):** Flask REST API (`GET /health`, `POST /predict`) loads the single `joblib` pipeline once at startup; Streamlit imports `HotelRecommender` via `streamlit_app/recommender.py`.
5. **Automation & Deployment (`docker/`, `k8s/`, `airflow/`, `jenkins/`):** Containerized Gunicorn API, Kubernetes Deployment + ClusterIP Service, Airflow 6-task DAG with quality gate, and Jenkins declarative CI/CD pipeline.

## 4. Architecture Diagram

```mermaid
flowchart TD
    U["users.csv (1,340 rows)"] --> GC["Gender Classification (Educational Only)\nsrc/train_classification.py"]

    F["flights.csv (271,888 rows)"] --> DV["Data Validation & Bounds Check\nsrc/preprocessing.py"]
    DV --> PP["Preprocessing Pipeline\nDateFeatureExtractor + ColumnTransformer"]
    PP --> RT["Regression Training & Tuning\nsrc/train_regression.py"]
    RT --> EV["Evaluation (MAE, MSE, RMSE, R2)"]
    EV --> MLF["MLflow Tracking & Registry\nmlflow_tracking/train_and_register_price_model.py"]
    MLF --> ART["Single Complete Pipeline Artifact\napi/artifacts/flight_price_pipeline.pkl"]
    ART --> API["Flask REST API (GET /health, POST /predict)\napi/app.py"]
    API --> DOC["Docker Container (Gunicorn :5001)\ndocker/Dockerfile"]
    DOC --> K8S["Kubernetes Deployment & Service\nk8s/deployment.yml + k8s/service.yml"]

    H["hotels.csv (40,552 rows)"] --> HR["Hotel Recommendation Engine\nsrc/recommendation.py"]
    F --> HR
    HR --> ST["Streamlit Travel Analytics & Recommender\nstreamlit_app/app.py"]

    AF["Apache Airflow DAG\nvoyage_flight_price_regression"] -. orchestrates .-> DV
    AF -. quality gate .-> ART

    JK["Jenkins CI/CD\njenkins/Jenkinsfile"] -. tests & builds .-> DOC
    JK -. conditional deploy .-> K8S
```
