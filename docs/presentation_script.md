# Capstone Presentation Speaking Script (40-Minute Plan)

> **Timing Summary:** Intro & Problem (4m) · Dataset & Architecture (4m) · Regression (6m) · Classification (3m) · Recommendation (4m) · Flask & Streamlit (5m) · MLflow (3m) · Docker & K8s (4m) · Airflow (3m) · Jenkins & Testing (2m) · Challenges & Conclusion (2m) = **40 minutes**.

---

### Slides 1–4: Introduction & Problem Statement (4 minutes)
- **Slide 1–2 — Title & Introduction:**
  - *Key points:* Introduce **Voyage Analytics: Integrating MLOps in Travel** and your role in building an end-to-end ML + MLOps system.
  - *What to explain:* Explain that corporate travel generates flight, hotel, and user data, and the goal is not just training models in notebooks, but packaging them cleanly for production.
  - *Transition:* "Let's look at the specific business problems and objectives we set out to solve."
- **Slide 3–4 — Problem Statement & Objectives:**
  - *Key points:* 3 ML problems (Flight Price Regression, Educational Gender Classification, Hotel Recommendation) + 7 MLOps components.
  - *What to explain:* Why each ML task needs a different approach (continuous price prediction vs. ethical demographic study vs. implicit-feedback ranking).
  - *Transition:* "Before writing any models, we audited the raw datasets."

### Slides 5–7: Dataset & System Architecture (4 minutes)
- **Slide 5–6 — Dataset Overview & Relationships:**
  - *Key points:* `users.csv` (1,340 rows), `flights.csv` (271,888 rows — 2 legs per `travelCode`), `hotels.csv` (40,552 rows — 9 unique hotels, 1-to-1 with city and price). Zero nulls, zero duplicates.
  - *What to explain:* Emphasize why checking join cardinality prevented accidental row multiplication when combining flights and hotels.
  - *Transition:* "Here is how all components connect in our system architecture."
- **Slide 7 — Overall System Architecture:**
  - *Key points:* Walk through `docs/project_architecture.md` Mermaid diagram.
  - *Suggested demo:* Show `docs/project_architecture.md` diagram briefly.
  - *Transition:* "Let's dive into our first ML component: Flight Price Regression."

### Slides 8–9: Flight Price Regression (6 minutes)
- **Slide 8 — Regression Setup & Hypothesis Tests:**
  - *Key points:* Target `price`; 7 raw features (`from`, `to`, `flightType`, `time`, `distance`, `agency`, `date`); `travelCode` and `userCode` excluded; `DateFeatureExtractor` inside the pipeline; Spearman/Kruskal-Wallis tests ($p < 0.001$).
  - *What to explain:* Why putting `DateFeatureExtractor` inside the Scikit-learn `Pipeline` prevents training-serving skew and double-preprocessing.
- **Slide 9 — Regression Model Comparison:**
  - *Key points:* Leakage-safe `GroupShuffleSplit` (`travelCode`) + `GroupKFold` CV: Linear Regression (`RMSE 102.10`), GBR (`40.25`), Decision Tree (`13.93`), Random Forest (`5.20`), **`RandomForestRegressor_Tuned` (`GroupKFold CV RMSE 0.58, Test MAE 0.0120, Test RMSE 0.2235, R² 1.0000`)**.
  - *Suggested demo:* Scroll through `notebooks/01_flight_price_regression.ipynb` charts (Price vs. Distance, Residuals, Feature Importance) and show `api/artifacts/flight_price_pipeline.pkl`.
  - *Transition:* "Next, let's examine the second ML component: Gender Classification."

### Slide 10: Gender Classification (3 minutes)
- **Slide 10 — Educational Gender Classification & Ethics:**
  - *Key points:* `users.csv` (`male` 452, `female` 448, `none` 440); features `age` and `company` only (`code` and `name` excluded). Best test accuracy `0.3806` (Logistic Regression) — near 33.3% random baseline.
  - *What to explain:* Clearly state why this is strictly educational: Chi-Square ($p=0.375$) and Kruskal-Wallis ($p=0.616$) confirm no strong signal, and predicting gender from corporate profile fields is inappropriate for real-world deployment.
  - *Transition:* "Now let's look at our third ML component: Hotel Recommendation."

### Slides 11–13: Hotel Recommendation & Reusable Modules (4 minutes)
- **Slide 11–12 — Hotel Recommendation & Evaluation:**
  - *Key points:* 9 city-bound hotels, no ratings/reviews in source data. Popularity baseline + personalized multi-signal ranking (destination affinity 40%, price alignment 25%, stay duration 15%, popularity 20%) + cold-start fallback. Temporal holdout: Hit Rate@3 = `0.3733`, Hit Rate@5 = `0.5600`.
  - *Suggested demo:* Show `notebooks/03_hotel_recommendation.ipynb` recommendation tables for rich, limited, and cold-start users.
- **Slide 13 — Reusable Production ML Modules:**
  - *Key points:* `src/preprocessing.py`, `src/train_regression.py`, `src/train_classification.py`, `src/recommendation.py`.
  - *Transition:* "Now let's see how these modules power our live Flask API and Streamlit app."

### Slides 14–15: Flask API & Streamlit Application (5 minutes)
- **Slide 14 — Flask REST API:**
  - *Key points:* `api/app.py`, `api/model_utils.py`, `api/schemas.py`. `GET /health` (`200` / `503`) and `POST /predict` with Pydantic validation (`400` / `422` / `503`).
  - *Suggested demo:* Run `python -m api.app` and send a live `curl` or Python request to `/health` and `/predict` (showing `1434.38`).
- **Slide 15 — Streamlit Application:**
  - *Key points:* `streamlit_app/app.py` + thin adapter `streamlit_app/recommender.py`. 5 sections, non-identifying traveler labels, Plotly charts.
  - *Suggested demo:* Run `streamlit run streamlit_app/app.py`, pick a traveler profile, adjust budget/destination filters, and show ranked hotels with explanations.
  - *Transition:* "To track experiments and model versions systematically, we integrated MLflow."

### Slide 16: MLflow Experiment Tracking (3 minutes)
- **Slide 16 — MLflow Tracking & Model Registry:**
  - *Key points:* `mlflow_tracking/train_and_register_price_model.py`, local SQLite `mlflow.db`, Experiment ID `1`, Run `d991e7d5d79045299b0edaf8619cf58b`, registered `voyage_flight_price_model` v1.
  - *Suggested demo:* Open `mlflow ui --backend-store-uri sqlite:///mlflow.db` and show the experiment runs, metrics, and registered model v1.
  - *Transition:* "Next, let's review how the API is packaged and scaled with Docker and Kubernetes."

### Slides 17–18: Docker & Kubernetes (4 minutes)
- **Slide 17 — Docker Containerization:**
  - *Key points:* `docker/Dockerfile` (`python:3.13-slim`, non-root `appuser`, Gunicorn `:5001`, `/app/api/artifacts` mount/copy).
  - *Demo note:* State honestly that `docker/Dockerfile` is implemented, while runtime `docker build` was blocked locally because Docker Desktop daemon was not running.
- **Slide 18 — Kubernetes Deployment & Scaling:**
  - *Key points:* `k8s/deployment.yml` (`replicas: 2`, `/health` readiness/liveness probes, CPU/memory limits) and `k8s/service.yml` (`ClusterIP` `80 -> 5001`).
  - *Demo note:* State honestly that YAML syntax is validated (`yaml.safe_load()`), while live cluster deployment is pending an active Kubernetes cluster.
  - *Transition:* "For automated retraining, we designed an Apache Airflow DAG."

### Slide 19: Apache Airflow (3 minutes)
- **Slide 19 — Airflow DAG & Quality Gate:**
  - *Key points:* `voyage_flight_price_regression`: `validate_data >> preprocess_data >> train_regression_model >> evaluate_model >> check_model_quality >> save_model_artifact`.
  - *What to explain:* Lightweight XCom metadata, staging artifact path, and quality gate (`R2 >= 0.90, RMSE <= 100.0`) preventing bad models from overwriting production.
  - *Demo note:* State honestly that Python syntax compiled cleanly, while live Airflow execution requires a Linux/Docker Airflow environment.
  - *Transition:* "Finally, let's look at CI/CD automation and testing."

### Slides 20–21: Jenkins CI/CD & Automated Testing (2 minutes)
- **Slide 20–21 — Jenkinsfile & Pytest Suites:**
  - *Key points:* 6-stage `Jenkinsfile` (Checkout → Setup → `compileall` → `pytest` → Docker Build → Conditional K8s Deploy).
  - *Suggested demo:* Run `python -m pytest tests/ -v` (8 passed) and `python -m pytest api/tests/ -v` (3 passed) live in the terminal.
  - *Transition:* "Let's wrap up with key challenges, limitations, and conclusions."

### Slides 22–25: Challenges, Future Work & Conclusion (2 minutes)
- **Slide 22–25 — Challenges, Future Work, Conclusion & Links:**
  - *Key points:* Windows Python 3.13 multiprocessing (`n_jobs=1`), MLflow 3.17 `skops_trusted_types`, 9-hotel catalog constraint, and pending Docker/K8s/Airflow/Jenkins runtime demos. Share `https://github.com/Ujwal-Bamb/voyage-analytics-mlops.git` and invite questions.
