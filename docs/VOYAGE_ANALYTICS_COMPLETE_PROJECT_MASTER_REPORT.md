# Voyage Analytics: Complete Project Audit & Master Technical Report

**Project Title:** Voyage Analytics: Integrating MLOps in Travel  
**Track / Module:** AlmaBetter ML Track — Productionization of ML Systems  
**Author:** Ujwal Vinod Bamb  
**GitHub Repository:** `https://github.com/Ujwal-Bamb/voyage-analytics-mlops`  
**Live Streamlit Application:** `https://voyage-analytics-mlops-opfetalz2dqbex9xxpnbrn.streamlit.app/`  
**Audit Date:** 2026-12-16

---

## 1. Executive Summary & Repository Overview

Voyage Analytics is an end-to-end machine learning and MLOps capstone built around three linked corporate travel datasets (`users.csv`, `flights.csv`, and `hotels.csv`). It encompasses three distinct ML workflows:
1. **Flight Price Prediction (Regression)** — `notebooks/01_flight_price_regression.ipynb` & `src/train_regression.py` (productionized via MLflow, Flask REST API, Docker, Kubernetes, Apache Airflow, and Jenkins CI/CD).
2. **Gender Classification (Classification / Educational Fairness Study)** — `notebooks/02_gender_classification.ipynb` & `src/train_classification.py` (intentionally kept offline and excluded from public serving endpoints).
3. **Hotel Recommendation (Ranking & Personalization)** — `notebooks/03_hotel_recommendation.ipynb` & `src/recommendation.py` (deployed interactively in Streamlit).

---

## 2. Dataset Audit (`data/`)

All three source datasets are stored in `data/` and hosted on GitHub for zero-upload Google Colab execution (`data/README.md`).

| Dataset | Rows × Cols | Primary Key / Granularity | Nulls / Exact Dups | Key Columns & Observed Distributions |
|---|---:|---|---|---|
| `data/users.csv` | `1,340 × 5` | `code` (`1,340` unique, `0`–`1339`) | `0` nulls, `0` dups | `company` (5 firms), `name` (1,338 unique), `gender` (`male` 452 / 33.73%, `female` 448 / 33.43%, `none` 440 / 32.84%), `age` (`21`–`65`, mean `42.74`) |
| `data/flights.csv` | `271,888 × 10` | No single-col PK; `135,944` unique `travelCode`s (**2 legs/trip**) | `0` nulls, `0` dups | `travelCode`, `userCode` (1,335 unique), `from`/`to` (9 cities), `flightType` (`firstClass` 116,418, `premium` 78,004, `economic` 77,466), `price` (`301.51`–`1754.17`, mean `957.38`), `time` (`0.44`–`2.44`), `distance` (`168.22`–`937.77`), `agency` (`Rainbow`, `CloudFy`, `FlyingDrops`), `date` (`2019-09-26` to `2023-07-24`) |
| `data/hotels.csv` | `40,552 × 8` | `travelCode` (`40,552` unique) | `0` nulls, `0` dups | `travelCode`, `userCode` (1,310 unique), `name` (9 hotels), `place` (9 cities, 1-to-1 with `name`), `days` (`1`–`4`, mean `2.50`), `price` (`60.39`–`313.02`/night), `total` (`price * days`), `date` (`2019-09-26` to `2023-07-13`) |

### Dataset Relationships & Leakage Finding
- `users.code` ↔ `flights.userCode`: One-to-Many (`1,335` matching users; `5` users have `0` flights).
- `users.code` ↔ `hotels.userCode`: One-to-Many (`1,310` matching users; `30` users have `0` hotels).
- `flights.travelCode` ↔ `hotels.travelCode`: Many-to-One (`40,552` matching `travelCode`s; `95,392` flight trips have no hotel).
- **Critical Leakage Finding:** `flights.csv` has **exactly 2 records per `travelCode`** (outbound and return legs). A naive row-level random train/test split leaks paired trip records across train and test, artificially inflating metrics. Both `src/train_regression.py` and Notebook 01 enforce `GroupShuffleSplit(groups=travelCode)` and `GroupKFold(groups=travelCode)`.

---

## 3. Notebook 1: Flight Price Regression (`notebooks/01_flight_price_regression.ipynb`)

- **Structure & Validation:** `273` cells (`51/51` code cells executed cleanly, `exit code 0`, `1,515,602` bytes; `nbformat.validate(): OK`).
- **Features Used:** `from`, `to`, `flightType`, `time`, `distance`, `agency`, `date` (transformed via `DateFeatureExtractor` into `year`, `month`, `day`, `dayofweek`). Excluded: `travelCode` and `userCode` (identifiers), `price` (target).
- **Splitting & Validation:** `GroupShuffleSplit(test_size=0.2, random_state=42)` on `travelCode` (`217,510` train rows, `54,378` test rows, **`0` overlapping `travelCode`s**) and `GroupKFold` cross-validation.
- **Hypothesis Tests (`alpha = 0.05`, trip-aggregated $n = 135,944$):**
  1. Trip **distance** vs. **price**: Spearman $\rho_s = 0.6936$, $p < 0.0001$ (**Reject $H_0$**).
  2. Trip **price** across **flightType**: Kruskal-Wallis, $p < 0.0001$ (**Reject $H_0$**).
  3. Trip **price** across **agency**: Kruskal-Wallis, $p < 0.0001$ (**Reject $H_0$**).
- **Model Results (Observed in Notebook & MLflow Run `91663f20c89f4059ac2c7bca8d24e2a0`):**
  - **Linear Regression (Reference Baseline):** Test `MAE = 80.6254`, `RMSE = 102.1002`, `R² = 0.9209`.
  - **Decision Tree Regressor:** Baseline `CV RMSE = 5.4205`, `Test RMSE = 13.9306`; Tuned (`RandomizedSearchCV`, `max_depth=20, min_samples_leaf=10`) `CV RMSE = 0.0000`, `Test RMSE = 0.0000`.
  - **Random Forest Regressor (Selected Production Model):** Baseline `CV RMSE = 1.6886`, `Test RMSE = 5.1975` (`R² = 0.9998`); Tuned (`n_estimators=30, max_depth=20, min_samples_leaf=5`) **`GroupKFold CV RMSE = 0.5790`**, **`Test MAE = 0.0120`**, **`Test MSE = 0.0499`**, **`Test RMSE = 0.2235`**, **`Test R² = 0.999999`**.
  - **Gradient Boosting Regressor:** Baseline `CV RMSE = 33.9916`, `Test RMSE = 40.2526`; Tuned (`n_estimators=100, max_depth=6, learning_rate=0.1`) `CV RMSE = 6.2186`, `Test RMSE = 12.744`.
- **Serialization & Reuse:** Saved as a complete `scikit-learn` `Pipeline` (`api/artifacts/flight_price_pipeline.pkl`, `4,725,379` bytes) via `joblib` and loaded once at startup by `api/model_utils.py`.

---

## 4. Notebook 2: Gender Classification (`notebooks/02_gender_classification.ipynb`)

- **Structure & Validation:** `236` cells (`44/44` code cells executed cleanly, `exit code 0`, `953,416` bytes; `nbformat.validate(): OK`).
- **Features & Ethics:** `code` and `name` are strictly excluded as identifiers; only `age` (`StandardScaler`) and `company` (`OneHotEncoder(handle_unknown='ignore')`) are used in a stratified 80/20 split (`StratifiedKFold` 5-fold CV).
- **Hypothesis Tests (`alpha = 0.05`, $n = 1,340$):**
  1. **age** across **gender**: Kruskal-Wallis $H = 0.9688$, $p = 0.6161$ (**Fail to Reject $H_0$**).
  2. **gender** vs. equal $1/3$ split: Chi-square goodness-of-fit $\chi^2 = 0.1672$, $p = 0.9198$ (**Fail to Reject $H_0$**).
  3. **company** vs. **gender** independence: Chi-square $\chi^2 = 8.6243$, $\text{dof} = 8$, $p = 0.3750$ (**Fail to Reject $H_0$**).
- **Model Results:**
  - **Majority-Class `DummyClassifier` Baseline:** Test Accuracy = `0.3358`, Weighted F1 = `0.1688`.
  - **Logistic Regression:** Baseline/Tuned (`C=0.1`) Test Accuracy = **`0.3806`**, Macro F1 = `0.3494`, Weighted F1 = **`0.3488`** (CV Acc `0.3265`).
  - **Decision Tree Classifier:** Baseline Test Acc = `0.3284`; Tuned (`max_depth=4, min_samples_leaf=5`) Test Acc = `0.3433`, Weighted F1 = `0.3358`.
  - **Random Forest Classifier:** Baseline Test Acc = `0.3358`; Tuned (`max_depth=5, min_samples_leaf=5`) Test Acc = `0.3284`, Weighted F1 = `0.3218`.
- **Interpretation & Boundary:** Near-random accuracy (~38% vs. 33.6% baseline) confirms **age** and **company** lack reliable signal to infer gender. Retained strictly as an educational fairness exercise; never exposed in `api/` or `streamlit_app/`.

---

## 5. Notebook 3: Hotel Recommendation (`notebooks/03_hotel_recommendation.ipynb`)

- **Structure & Validation:** `289` cells (`37/37` code cells executed cleanly, `exit code 0`, `1,041,733` bytes; `nbformat.validate(): OK`), aligned to the 11-section academic structure with Section `5.1`–`5.13` Feature Engineering.
- **Hypothesis Tests (`alpha = 0.05`):**
  1. **days** vs. **total** ($n = 40,552$): Spearman $\rho_s = 0.7472$, $p < 0.0001$ (**Reject $H_0$**).
  2. **total** across 9 hotels ($n = 40,552$): Kruskal-Wallis $H = 16,102.4565$, $p < 0.0001$ (**Reject $H_0$**).
  3. **unique_flight_trips** vs. **hotel_bookings** ($n = 1,340$ users): Spearman $\rho_s = 0.9708$, $p < 0.0001$ (**Reject $H_0$**).
- **Strategies & Production Weights (`src/recommendation.py`):**
  1. **Popularity Baseline:** Global booking count ranking (`Hit Rate@3 = 0.3567`, `Precision@3 = 0.1189`, `NDCG@3 = 0.2578`).
  2. **HotelRecommender Multi-Signal (Selected):** Combines **Destination affinity (40%: 65% hotel history, 35% flight arrivals)**, **Nightly price alignment (25%)**, **Stay duration fit (15%)**, and **Popularity prior (20%)** with cold-start preference fallback (`Hit Rate@3 = 0.3733`, `Precision@3 = 0.1244`, `NDCG@3 = 0.2595`, `Hit Rate@5 = 0.5600` on `300`-user temporal holdout).
  3. **Collaborative Filtering (User-Item Cosine Similarity):** `Hit Rate@3 = 0.3667`, `Precision@3 = 0.1222`, `NDCG@3 = 0.2640`; tuned on a chronological validation split (`top_n_neighbors` in `[10, 20, 30, 50]`) without touching the test set.
- **Limitations:** Only `9` hotels (1-to-1 with `9` cities) and no explicit user ratings, reviews, or amenity fields.

---

## 6. MLOps Infrastructure Audit

| Component | Key Files & Configuration | Verification Status |
|---|---|---|
| **Flask REST API** | `api/app.py`, `api/model_utils.py`, `api/schemas.py` (`FlightPredictionRequest` Pydantic schema, `1 MB` payload cap, `/health` & `/predict`) | **Tested locally** (`3` API pytest tests passed; real `.pkl` returns `200`, `predicted_price: 1434.38`) |
| **Streamlit App** | `streamlit_app/app.py`, `streamlit_app/recommender.py` (5 pages: Home / Project Overview, Hotel Recommendations, Hotel & Destination Insights, User Preference Exploration, Travel Analytics Dashboard; hides PII) | **Deployed on Streamlit Cloud** + verified locally (`/_stcore/health` -> `200 ok`) |
| **MLflow** | `mlflow_tracking/train_and_register_price_model.py` (`mlflow.db` SQLite backend, experiment `voyage_flight_price_regression`, model `voyage_flight_price_model` v3) | **Runtime verified** (Run `91663f20c89f4059ac2c7bca8d24e2a0` `FINISHED`) |
| **Docker** | `docker/Dockerfile` (`python:3.13-slim`, non-root `appuser`, Gunicorn `--workers 2 --bind 0.0.0.0:5001 api.app:app`) | **Built & verified locally** (`voyage-analytics-api:latest`, `/health` & `/predict` -> `200`) |
| **Kubernetes** | `k8s/deployment.yml` (`replicas: 2`, `RollingUpdate`, `/health` probes, `250m`/`512Mi` requests) & `k8s/service.yml` (`ClusterIP`, `80 -> 5001`) | **Verified locally on Docker Desktop K8s** (`2/2` pods `Running`; **not** a cloud K8s deployment) |
| **Apache Airflow** | `airflow/dags/voyage_regression_dag.py` (`validate_data -> preprocess_data -> train_regression_model -> evaluate_model -> check_model_quality -> save_model_artifact`, gate `R2 >= 0.90, RMSE <= 100.0`) | **DAG compiled & UI screenshot captured** (`docs/screenshots/airflow-dag-success.png`); note `PROJECT_STATUS.md` still lists Airflow/Jenkins as pending from an earlier milestone |
| **Jenkins CI/CD** | `jenkins/Jenkinsfile` (Checkout -> Env Setup -> Code Quality `compileall` -> Automated Tests JUnit -> Docker Build -> Conditional K8s Deploy `ENABLE_K8S_DEPLOY='false'`) | **Build #2 screenshots captured** (`jenkins-build-success.png`, `jenkins-pipeline-success.png`); K8s stage conditional |

---

## 7. Automated Testing & Validation (Verified 2026-12-16)

- **`python -m pytest tests/ api/tests/ -v`:** **12 passed in 13.75s** (`0` failed, `0` skipped):
  - `tests/test_preprocessing.py`: 6 passed (dataset schema, bounds, `DateFeatureExtractor`, `ColumnTransformer`, target leakage check, `GroupShuffleSplit` disjointness).
  - `tests/test_training.py`: 3 passed (regression pipeline fit/serialize/reload, classification pipeline, `HotelRecommender` popular/personalized/cold-start).
  - `api/tests/test_api.py`: 3 passed (`/health`, `/predict` validation errors, missing/corrupt artifact `503`).
- **`nbformat.validate()`:** All 3 notebooks valid (`OK`), all executed end-to-end (`51/51`, `44/44`, `37/37` code cells).

---

## 8. Screenshot Evidence Inventory (`docs/screenshots/`)

All **15** high-resolution PNG screenshots are tracked in Git (`git ls-files docs/screenshots`):
- **Flask API:** `api-health.png`, `api-prediction.png`
- **Streamlit App:** `streamlit-home.png`, `streamlit-hotel-recommendations.png`, `hotel-destination-insights.png`, `user-preference-exploration.png`, `travel-analytics-dashboard.png`
- **MLflow:** `mlflow-run-metrics.png`, `mlflow-model-artifacts.png`
- **Docker:** `docker-image.png`, `docker-container-running.png`
- **Kubernetes:** `kubernetes-deployment.png`
- **Airflow:** `airflow-dag-success.png`
- **Jenkins:** `jenkins-build-success.png`, `jenkins-pipeline-success.png`

---

## 9. Discrepancies, Pending Items & Video Presentation Scope

- **Documented Discrepancy:** `PROJECT_STATUS.md` (written prior to later screenshots) still lists Airflow and Jenkins execution as pending, whereas `docs/screenshots/` now contains `airflow-dag-success.png`, `jenkins-build-success.png`, and `jenkins-pipeline-success.png` (and `PROJECT_STATUS.md` lists earlier notebook cell counts `101`/`85`/`76` before the recent expansions to `273`/`236`/`289`).
- **Submission Readiness:**
  - **Completed & Verified:** 3 Colab-ready notebooks, Project Summaries, GitHub repo, `README.md`, `docs/*.md`, 15 screenshots, 12/12 pytest suite, Word documentation (`Voyage_Analytics_MLOps_Workflow_Documentation_Final_2.docx`).
  - **Pending User Actions:** Record/upload final presentation video, verify Google Drive notebook sharing permissions (if required by portal), and submit links on AlmaBetter dashboard.
- **Official Video Presentation Distinction:** The AlmaBetter MLOps video guidelines focus the productionization walkthrough on the **flight price regression** pipeline (MLflow, Flask API, Docker, Kubernetes, Airflow, Jenkins), while the capstone also requires presenting all **three individual ML notebooks** (Regression, Educational Gender Classification, and Hotel Recommendation + Streamlit).
