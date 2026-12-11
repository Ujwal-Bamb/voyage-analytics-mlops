# Voyage Analytics: Integrating MLOps in Travel

**Capstone Project — Productionization of ML Systems**

> **Repository URL:** `https://github.com/Ujwal-Bamb/voyage-analytics-mlops.git`  
> **Author / Contributor:** `Ujwal Bamb`

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement & Objectives](#problem-statement--objectives)
3. [Datasets & Relationships](#datasets--relationships)
4. [Machine Learning Tasks & Results](#machine-learning-tasks--results)
5. [Project Architecture](#project-architecture)
6. [Repository Structure](#repository-structure)
7. [MLOps Components](#mlops-components)
8. [How to Run & Test](#how-to-run--test)
9. [Environment & Artifact Handling](#environment--artifact-handling)
10. [Limitations & Future Improvements](#limitations--future-improvements)
11. [Documentation Links](#documentation-links)

---

## Project Overview

**Voyage Analytics: Integrating MLOps in Travel** is an end-to-end machine learning and MLOps capstone built around corporate travel records (users, flights, and hotel bookings). It pairs reproducible Scikit-learn pipelines and Google Colab notebooks with MLflow experiment tracking, a Flask REST API, a Streamlit travel intelligence UI, Pytest suites, Docker, Kubernetes, Apache Airflow, and Jenkins CI/CD.

## Problem Statement & Objectives

1. **Flight Price Prediction (Regression):** Estimate flight ticket `price` from route, cabin class, agency, distance, duration, and date while preventing target or identifier leakage.
2. **Gender Classification (Classification — Educational Only):** Study demographic classification on `users.csv` while documenting strict privacy, fairness, and non-deployment boundaries.
3. **Hotel Recommendation (Recommendation System):** Rank hotels using booking popularity, destination affinity, nightly spend, and stay duration with cold-start fallback and zero fabricated ratings.
4. **MLOps Productionization:** Operationalize the regression pipeline with MLflow tracking/registry, Flask REST serving, Docker, Kubernetes, Airflow orchestration, and Jenkins CI/CD.

## Datasets & Relationships

Source CSVs are stored in [`data/`](data/) inside the repository (`data/users.csv`, `data/flights.csv`, `data/hotels.csv`) and are automatically loaded from GitHub raw URLs when running in Google Colab (see [data/README.md](data/README.md)):

| Dataset | Shape | Primary Key | Nulls / Duplicates | Summary |
| --- | --- | --- | --- | --- |
| `users.csv` | 1,340 × 5 | `code` | 0 / 0 | `company` (5), `name` (PII excluded), `gender` (`male`: 452, `female`: 448, `none`: 440), `age` (21–65) |
| `flights.csv` | 271,888 × 10 | `travelCode` (2 legs/trip) | 0 / 0 | 9 cities, 3 `flightType`s, 3 `agency`s, `price` (`301.51–1754.17`), `distance`, `time`, `date` |
| `hotels.csv` | 40,552 × 8 | `travelCode` | 0 / 0 | 9 unique hotels mapped 1-to-1 to 9 `place`s and nightly `price` (`60.39–313.02`), `days` (1–4) |

**Verified Relationships:**
- `users.code` ↔ `flights.userCode`: One-to-Many (1,335 users matched; 5 without flights).
- `users.code` ↔ `hotels.userCode`: One-to-Many (1,310 users matched; 30 without hotels).
- `flights.travelCode` ↔ `hotels.travelCode`: Many-to-One (40,552 matched trips; 95,392 flight trips without hotels).

## Machine Learning Tasks & Results

| Task | Module & Notebook | Best / Evaluated Result (Actual) |
| --- | --- | --- |
| **Flight Price Regression** | [src/train_regression.py](src/train_regression.py), [01_flight_price_regression.ipynb](notebooks/01_flight_price_regression.ipynb) | `RandomForestRegressor_Tuned` (`GroupShuffleSplit` on `travelCode`): Test MAE=`0.0120`, RMSE=`0.2235`, R²=`1.0000` (`GroupKFold` CV RMSE=`0.58`) |
| **Gender Classification (Educational)** | [src/train_classification.py](src/train_classification.py), [02_gender_classification.ipynb](notebooks/02_gender_classification.ipynb) | `LogisticRegression`: Test Accuracy=`0.3806`, F1(weighted)=`0.3488` (near 33.3% random baseline) |
| **Hotel Recommendation** | [src/recommendation.py](src/recommendation.py), [03_hotel_recommendation.ipynb](notebooks/03_hotel_recommendation.ipynb) | Temporal holdout (300 users): Hit Rate@3=`0.3733` (`Precision@3=0.1244`), Hit Rate@5=`0.5600` |

## Technology Stack

- **Core ML & Data:** Python 3.13, pandas, NumPy, scikit-learn, joblib, SciPy, matplotlib, seaborn, Plotly
- **Serving & UI:** Flask, Pydantic, Gunicorn, Streamlit
- **Testing & MLOps:** pytest, MLflow, Docker, Kubernetes, Apache Airflow, Jenkins

## Project Architecture

See [docs/project_architecture.md](docs/project_architecture.md) for the full Mermaid architecture diagram and data flows.

## Repository Structure

```text
voyage-analytics-mlops/
├── README.md
├── PROJECT_STATUS.md
├── .gitignore
├── .env.example
├── requirements.txt
├── data/
│   ├── README.md
│   ├── users.csv
│   ├── flights.csv
│   └── hotels.csv
├── notebooks/
│   ├── 01_flight_price_regression.ipynb
│   ├── 02_gender_classification.ipynb
│   └── 03_hotel_recommendation.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train_regression.py
│   ├── train_classification.py
│   └── recommendation.py
├── mlflow_tracking/
│   ├── train_and_register_price_model.py
│   └── requirements.txt
├── api/
│   ├── app.py
│   ├── model_utils.py
│   ├── schemas.py
│   ├── requirements.txt
│   ├── artifacts/
│   │   └── README.md
│   └── tests/
│       └── test_api.py
├── streamlit_app/
│   ├── app.py
│   ├── recommender.py
│   ├── requirements.txt
│   └── artifacts/
│       └── README.md
├── docker/
│   └── Dockerfile
├── k8s/
│   ├── deployment.yml
│   └── service.yml
├── airflow/
│   └── dags/
│       └── voyage_regression_dag.py
├── jenkins/
│   └── Jenkinsfile
├── tests/
│   ├── test_preprocessing.py
│   └── test_training.py
└── docs/
    ├── project_architecture.md
    ├── regression_workflow.md
    ├── classification_workflow.md
    ├── recommendation_workflow.md
    ├── api_documentation.md
    ├── streamlit_documentation.md
    ├── mlflow_documentation.md
    ├── docker_documentation.md
    ├── kubernetes_documentation.md
    ├── airflow_documentation.md
    ├── jenkins_documentation.md
    ├── final_implementation_audit.md
    ├── screenshot_evidence_checklist.md
    ├── technical_implementation_and_screenshots.md
    ├── presentation_slides_outline.md
    ├── presentation_script.md
    └── final_submission_checklist.md
```

## MLOps Components

- **Flask REST API (`api/`):** Serves `GET /health` and `POST /predict` using Pydantic validation and one-time startup loading of `api/artifacts/flight_price_pipeline.pkl`. Tested locally (`3 passed`).
- **Streamlit App (`streamlit_app/`):** 5-page analytics & hotel recommendation UI delegating directly to `src/recommendation.py`. Tested locally.
- **MLflow (`mlflow_tracking/`):** Logs nested candidate runs, metrics, artifacts, and registers `voyage_flight_price_model` v1 in SQLite (`mlflow.db`). Runtime verified.
- **Docker (`docker/Dockerfile`):** `python:3.13-slim`, non-root `appuser`, Gunicorn on port `5001`. Implemented; runtime build pending Docker daemon.
- **Kubernetes (`k8s/`):** `Deployment` (`replicas: 2`, `/health` probes) and `ClusterIP` `Service` (`80 -> 5001`). YAML validated; cluster deployment pending.
- **Apache Airflow (`airflow/dags/voyage_regression_dag.py`):** 6-task DAG `voyage_flight_price_regression` with quality gate (`R2 >= 0.90, RMSE <= 100`). Syntax compiled; Airflow runtime pending.
- **Jenkins (`jenkins/Jenkinsfile`):** 6-stage declarative pipeline with JUnit test reporting and conditional K8s deployment. Implemented; controller run pending.

## Running in Google Colab

All three notebooks are **zero-upload Colab ready**—they automatically clone the repository's `src/` modules and load `data/users.csv`, `data/flights.csv`, and `data/hotels.csv` directly from GitHub (`https://raw.githubusercontent.com/Ujwal-Bamb/voyage-analytics-mlops/main/data/`) without requiring `files.upload()` or Google Drive mounts:

1. Open any notebook in Google Colab using the links below (replace the placeholder URLs with your actual shared Colab links).
2. Click **Runtime → Run all**.
3. The setup and data-loading cells automatically fetch `src/` and `data/*.csv` from GitHub.

| Notebook | Google Colab Link (Placeholder — Replace with Actual Link) |
| --- | --- |
| **01 — Flight Price Regression** | `[https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/01_flight_price_regression.ipynb]` |
| **02 — Gender Classification** | `[https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/02_gender_classification.ipynb]` |
| **03 — Hotel Recommendation** | `[https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/03_hotel_recommendation.ipynb]` |

## How to Run & Test Locally

Run from `voyage-analytics-mlops/`:

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r api/requirements.txt
pip install -r streamlit_app/requirements.txt
pip install -r mlflow_tracking/requirements.txt

# Train & track regression pipeline
python -m src.train_regression
python -m mlflow_tracking.train_and_register_price_model

# Run Flask API (port 5001) and Streamlit app
python -m api.app
streamlit run streamlit_app/app.py

# Run automated tests
python -m pytest tests/ -v
python -m pytest api/tests/ -v
```

## Environment & Artifact Handling

- Copy `.env.example` to `.env` to override `VOYAGE_DATA_DIR`, `USERS_CSV_PATH`, `FLIGHTS_CSV_PATH`, `HOTELS_CSV_PATH`, `FLIGHT_PRICE_MODEL_PATH`, or `MLFLOW_TRACKING_URI`.
- Large generated `.pkl` artifacts (`api/artifacts/flight_price_pipeline.pkl`) and `mlflow.db` are excluded via `.gitignore`; regenerate locally with `python -m src.train_regression` or mount into Docker/Kubernetes at `/app/api/artifacts/`.

## Limitations & Future Improvements

- **Limitations:** Docker, Kubernetes, Airflow, and Jenkins require container/cluster runtimes not active on the local Windows host; hotel catalog has 9 city-bound hotels without ratings; gender classification is educational-only.
- **Future Work:** Add real-time hotel availability/ratings, deploy to a live Kubernetes cluster, and enable remote MLflow tracking.

## Documentation Links

- [Project Status Tracker](PROJECT_STATUS.md) · [Final Implementation Audit](docs/final_implementation_audit.md)
- [Architecture](docs/project_architecture.md) · [Regression](docs/regression_workflow.md) · [Classification](docs/classification_workflow.md) · [Recommendation](docs/recommendation_workflow.md)
- [Flask API](docs/api_documentation.md) · [Streamlit](docs/streamlit_documentation.md) · [MLflow](docs/mlflow_documentation.md) · [Docker](docs/docker_documentation.md) · [Kubernetes](docs/kubernetes_documentation.md) · [Airflow](docs/airflow_documentation.md) · [Jenkins](docs/jenkins_documentation.md)
- [Screenshot Checklist](docs/screenshot_evidence_checklist.md) · [Google Doc Content](docs/technical_implementation_and_screenshots.md) · [Slides Outline](docs/presentation_slides_outline.md) · [Speaking Script](docs/presentation_script.md) · [Submission Checklist](docs/final_submission_checklist.md)
