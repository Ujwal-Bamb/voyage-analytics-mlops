# Capstone Presentation Slides Outline (25 Slides — 40-Minute Plan)

> **Duration Note:** Course instructions mention both 15-minute and 40-minute minimums; prepare for the stricter **40-minute** requirement unless confirmed otherwise by your instructor.

| Slide # | Slide Title | Key Content | Timing |
| ---: | --- | --- | ---: |
| 1 | Title Slide | **Voyage Analytics: Integrating MLOps in Travel** — Productionization of ML Systems Capstone | 1 min |
| 2 | Introduction | Corporate travel intelligence problem & end-to-end ML + MLOps scope | 1 min |
| 3 | Problem Statement | Ticket price estimation, educational demographic analysis, & hotel recommendation without ratings | 1 min |
| 4 | Project Objectives | 3 ML tasks + 7 MLOps pillars (MLflow, Flask, Streamlit, Docker, K8s, Airflow, Jenkins) | 1 min |
| 5 | Dataset Overview | `users.csv` (1,340), `flights.csv` (271,888), `hotels.csv` (40,552) — 0 nulls, 0 duplicates | 1.5 min |
| 6 | Dataset Relationships | One-to-Many (`users`↔`flights`, `users`↔`hotels`), Many-to-One (`flights`↔`hotels`, 2 legs/`travelCode`) | 1.5 min |
| 7 | Overall System Architecture | Mermaid end-to-end flow from CSVs → `src/` → MLflow → Flask/Docker/K8s & Streamlit | 1 min |
| 8 | Flight Price Regression | Target `price`, 7 raw features, excluding `travelCode`/`userCode`, `DateFeatureExtractor`, 3 hypothesis tests | 3 min |
| 9 | Regression Model Comparison | Linear (RMSE 102.10), GBR (40.25), DT (13.93), RF (5.20), **RF Tuned (GroupKFold CV 0.58, Test RMSE 0.2235, R² 1.0000)** | 3 min |
| 10 | Gender Classification (Educational) | `users.csv`, `age` + `company` only (no PII), LogisticRegression (Acc 0.3806), ethics & non-deployment | 3 min |
| 11 | Hotel Recommendation | 9 city-bound hotels, popularity baseline + multi-signal ranking + cold-start fallback | 2 min |
| 12 | Model Evaluation (Recommendation & Summary) | Temporal last-booking holdout: Hit Rate@3 = 0.3733, Hit Rate@5 = 0.5600; no fake ratings | 2 min |
| 13 | Reusable Production ML Modules | `src/preprocessing.py`, `train_regression.py`, `train_classification.py`, `recommendation.py` | 1 min |
| 14 | Flask REST API | `GET /health`, `POST /predict`, Pydantic validation, single-pipeline `.pkl` (4.76 MB), status codes | 2.5 min |
| 15 | Streamlit Application | 5-screen interactive travel analytics & hotel recommender reusing `src/recommendation.py` | 2.5 min |
| 16 | MLflow Experiment Tracking | SQLite backend (`mlflow.db`), nested runs, `voyage_flight_price_model` v1 registered | 3 min |
| 17 | Docker Containerization | `docker/Dockerfile` (`python:3.13-slim`, non-root `appuser`, Gunicorn `:5001`) | 2 min |
| 18 | Kubernetes Deployment | `k8s/deployment.yml` (`replicas: 2`, `/health` probes), `k8s/service.yml` (`ClusterIP`), scaling | 2 min |
| 19 | Apache Airflow Orchestration | 6-task DAG `voyage_flight_price_regression` with quality gate (`R2 >= 0.90, RMSE <= 100`) | 3 min |
| 20 | Jenkins CI/CD | 6-stage `Jenkinsfile`: Checkout → Setup → `compileall` → `pytest` → Docker → Conditional K8s | 1 min |
| 21 | Automated Testing | `pytest tests/ -v` (8 passed) & `pytest api/tests/ -v` (3 passed) | 1 min |
| 22 | Challenges & Limitations | Windows `n_jobs=1`, MLflow `skops_trusted_types`, 9-hotel catalog, pending Docker/K8s/Airflow/Jenkins runtime | 1 min |
| 23 | Future Improvements | Real-time hotel ratings/availability, remote MLflow server, live K8s + Prometheus monitoring | 0.5 min |
| 24 | Conclusion | Key takeaways: modular code, leak-free single pipeline, ethical ML boundaries, honest MLOps status | 0.5 min |
| 25 | GitHub Repository & Submission Details | `https://github.com/Ujwal-Bamb/voyage-analytics-mlops.git`, Colab links, Google Doc, & Q&A | — |
