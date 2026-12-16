# Voyage Analytics: Integrating MLOps in Travel

**Capstone Project — Productionization of ML Systems**

> **Repository URL:** `https://github.com/Ujwal-Bamb/voyage-analytics-mlops`  
> **Author / Contributor:** `Ujwal Bamb`

---

## 🚀 Live Application

Explore Voyage Analytics: [Open Live Streamlit Application](https://voyage-analytics-mlops-opfetalz2dqbex9xxpnbrn.streamlit.app/)

The deployed application provides an interactive interface for exploring the Voyage Analytics travel intelligence project, including its available analytics and hotel recommendation features.

## 🔗 Quick Links

- **Live Application:** https://voyage-analytics-mlops-opfetalz2dqbex9xxpnbrn.streamlit.app/
- **GitHub Repository:** https://github.com/Ujwal-Bamb/voyage-analytics-mlops
- **Flight Price Regression Notebook:** [GitHub](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/01_flight_price_regression.ipynb)
- **Gender Classification Notebook:** [GitHub](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/02_gender_classification.ipynb)
- **Hotel Recommendation Notebook:** [GitHub](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/03_hotel_recommendation.ipynb)
- **Project Status:** [PROJECT_STATUS.md](PROJECT_STATUS.md)
- **Project Architecture:** [Architecture Documentation](docs/project_architecture.md)

---

## Table of Contents

1. [Live Application](#-live-application)
2. [Quick Links](#-quick-links)
3. [Project Overview](#project-overview)
4. [Problem Statement & Objectives](#problem-statement--objectives)
5. [Datasets & Relationships](#datasets--relationships)
6. [Machine Learning Tasks & Results](#machine-learning-tasks--results)
7. [Project Architecture](#project-architecture)
8. [Repository Structure](#repository-structure)
9. [MLOps Components](#mlops-components)
10. [Running in Google Colab](#running-in-google-colab)
11. [How to Run & Test Locally](#how-to-run--test-locally)
12. [Environment & Artifact Handling](#environment--artifact-handling)
13. [Limitations & Future Improvements](#limitations--future-improvements)
14. [Documentation Links](#documentation-links)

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
    ├── technical_implementation_and_screenshots.md
    └── screenshots/
```

## MLOps Components

- **Flask REST API (`api/`):** Serves `GET /health` and `POST /predict` using Pydantic validation and one-time startup loading of `api/artifacts/flight_price_pipeline.pkl`. Tested locally (`3 passed`).
- **Streamlit App (`streamlit_app/`):** 5-page analytics & hotel recommendation UI delegating directly to `src/recommendation.py`. Deployed live on Streamlit Community Cloud and tested locally.
- **MLflow (`mlflow_tracking/`):** Logs nested candidate runs, metrics, artifacts, and registers `voyage_flight_price_model` (v3) in SQLite (`mlflow.db`). Runtime verified.
- **Docker (`docker/Dockerfile`, `.dockerignore`):** `python:3.13-slim`, non-root `appuser`, Gunicorn on port `5001`. Image `voyage-analytics-api:latest` built and container `voyage-api` verified locally (`/health` → `200`, `/predict` → `200`).
- **Kubernetes (`k8s/`):** `Deployment` (`replicas: 2`, `/health` probes) and `ClusterIP` `Service` (`80 -> 5001`). Verified locally on Docker Desktop Kubernetes (`2/2` pods ready, service `/health` → `200`, `/predict` → `200`).
- **Apache Airflow (`airflow/dags/voyage_regression_dag.py`):** 6-task DAG `voyage_flight_price_regression` with quality gate (`R2 >= 0.90, RMSE <= 100`). DAG compiled and UI execution screenshot captured (`docs/screenshots/airflow-dag-success.png`).
- **Jenkins (`jenkins/Jenkinsfile`):** 6-stage declarative pipeline with JUnit test reporting and conditional K8s deployment (`ENABLE_K8S_DEPLOY='false'`). Build #2 screenshots captured (`docs/screenshots/jenkins-build-success.png`, `docs/screenshots/jenkins-pipeline-success.png`).

## Project Notebooks (Google Colab & Google Drive)

| Notebook | GitHub Source | External Colab / Drive Link |
| --- | --- | --- |
| **Flight Price Regression** | [01_flight_price_regression.ipynb](notebooks/01_flight_price_regression.ipynb) | [Open in Google Colab](https://colab.research.google.com/drive/1WOcdzgvnT4ST6kyssMxSlzwhjEQULgeT?usp=sharing) |
| **Gender Classification (Educational)** | [02_gender_classification.ipynb](notebooks/02_gender_classification.ipynb) | [View on Google Drive (File Link)](https://drive.google.com/file/d/1v87JsRpDXchgnvf84D0DwQO2N5FtR1vZ/view?usp=sharing) |
| **Hotel Recommendation** | [03_hotel_recommendation.ipynb](notebooks/03_hotel_recommendation.ipynb) | [Open in Google Colab](https://colab.research.google.com/drive/1JP1SsgB6-7JzhS8d6-gs57h3j2LQ0tvm?usp=sharing) |

> **Note:** The Gender Classification link above is a Google Drive file link rather than a direct Colab URL; all three notebooks also load datasets directly from GitHub (`data/`) without manual uploads.

## Visual Evidence & Screenshots

| Component | Screenshot |
| --- | --- |
| **Flask API (`POST /predict`)** | ![API Prediction](docs/screenshots/api-prediction.png) |
| **Streamlit Hotel Recommendations** | ![Streamlit Recommendations](docs/screenshots/streamlit-hotel-recommendations.png) |
| **MLflow Run & Metrics** | ![MLflow Run](docs/screenshots/mlflow-run-metrics.png) |
| **Kubernetes Deployment (Local)** | ![Kubernetes Deployment](docs/screenshots/kubernetes-deployment.png) |
| **Apache Airflow DAG** | ![Airflow DAG](docs/screenshots/airflow-dag-success.png) |
| **Jenkins Pipeline** | ![Jenkins Pipeline](docs/screenshots/jenkins-pipeline-success.png) |

All 15 project screenshots are stored in [`docs/screenshots/`](docs/screenshots/) and embedded in their respective component documents under `docs/`.

## Running in Google Colab

All three notebooks are **zero-upload Colab ready**—they clone the GitHub repository and load `data/users.csv`, `data/flights.csv`, and `data/hotels.csv` directly without requiring `files.upload()` or Google Drive mounts:

| Notebook | GitHub Source | Open in Google Colab |
| --- | --- | --- |
| **Flight Price Regression** | [View Notebook](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/01_flight_price_regression.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/01_flight_price_regression.ipynb) |
| **Gender Classification** | [View Notebook](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/02_gender_classification.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/02_gender_classification.ipynb) |
| **Hotel Recommendation** | [View Notebook](https://github.com/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/03_hotel_recommendation.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ujwal-Bamb/voyage-analytics-mlops/blob/main/notebooks/03_hotel_recommendation.ipynb) |

- The GitHub links allow visitors to inspect the original notebooks.
- The Colab links allow visitors to execute the notebooks in Google Colab.
- The notebooks use the repository's GitHub-hosted datasets and project modules.
- Select **Runtime → Run all** to execute each notebook, subject to required dependencies and runtime availability.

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

- **Limitations:** Apache Airflow full DAG execution and Jenkins controller pipeline execution remain pending; Kubernetes was tested locally on Docker Desktop rather than a cloud cluster; hotel catalog has 9 city-bound hotels without ratings; gender classification is educational-only.
- **Future Work:** Add real-time hotel availability/ratings, deploy to a live Kubernetes cluster, and enable remote MLflow tracking.

## Documentation Links

- [Project Status Tracker](PROJECT_STATUS.md) · [Master Technical Report](docs/VOYAGE_ANALYTICS_COMPLETE_PROJECT_MASTER_REPORT.md) · [Technical Implementation & Screenshots](docs/technical_implementation_and_screenshots.md)
- [Architecture](docs/project_architecture.md) · [Regression](docs/regression_workflow.md) · [Classification](docs/classification_workflow.md) · [Recommendation](docs/recommendation_workflow.md)
- [Flask API](docs/api_documentation.md) · [Streamlit](docs/streamlit_documentation.md) · [MLflow](docs/mlflow_documentation.md) · [Docker](docs/docker_documentation.md) · [Kubernetes](docs/kubernetes_documentation.md) · [Airflow](docs/airflow_documentation.md) · [Jenkins](docs/jenkins_documentation.md)
