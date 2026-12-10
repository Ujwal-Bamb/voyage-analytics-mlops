# Screenshot & Evidence Checklist

Capture **genuine** screenshots from the running applications only. Never fabricate images, metrics, or credentials.

## 1. Flask REST API (`Tested locally` — Ready to capture)
- [ ] **Flask API Running:** Start `python -m api.app` in terminal and capture the startup log (`Running on http://127.0.0.1:5001`).
- [ ] **`/health` Response:** Run `curl http://localhost:5001/health` (or browser/Postman) showing HTTP 200 and `"model_loaded": true`.
- [ ] **Valid `/predict` Request & Response:** Run `curl -X POST http://localhost:5001/predict ...` showing the JSON request and `200 OK` response (`"predicted_price": 1434.38`).

## 2. Streamlit Application (`Tested locally` — Ready to capture)
- [ ] **Home / Project Overview:** Run `streamlit run streamlit_app/app.py` and capture the Home screen with the 4 metric cards.
- [ ] **Hotel Recommendations & Results:** Open `Hotel Recommendations`, select a traveler profile and filters, and capture the ranked recommendation table with `Why Recommended` explanations.
- [ ] **Travel Analytics Dashboard:** Open `Hotel & Destination Insights` and `Travel Analytics Dashboard` and capture the Plotly charts.

## 3. MLflow (`Runtime verified` — Ready to capture)
- [ ] **MLflow Experiment Page:** Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` and capture `http://127.0.0.1:5000` showing `voyage_flight_price_regression` and nested model runs.
- [ ] **Run Parameters & Metrics:** Click Run `d991e7d5d79045299b0edaf8619cf58b` and capture logged params (`best_model`, `train_rows`) and metrics (`mae`, `rmse`, `r2`).
- [ ] **Model Artifact & Registered Model:** Capture the `Artifacts` tab (`api_pipeline/flight_price_pipeline.pkl`) and `Models` tab (`voyage_flight_price_model` Version 1).

## 4. Docker (`Pending` — Requires starting Docker Desktop)
- [ ] **Docker Build:** Start Docker Desktop, run `docker build -f docker/Dockerfile -t voyage-analytics-api:latest .`, and capture the successful build output.
- [ ] **Running Container & Health Check:** Run `docker run -d -p 5001:5001 voyage-analytics-api:latest`, `docker ps`, and `curl http://localhost:5001/health`.

## 5. Kubernetes (`Pending` — Requires local/cloud cluster such as Minikube/kind)
- [ ] **Manifests:** Capture `k8s/deployment.yml` and `k8s/service.yml` (or `kubectl apply -f k8s/` output).
- [ ] **Pods, Services & Scaling:** Capture `kubectl get deployments,pods,services` and `kubectl scale deployment voyage-analytics-api --replicas=3`.

## 6. Apache Airflow (`Pending` — Requires Linux/Docker Airflow instance)
- [ ] **DAG in Airflow UI:** Capture `voyage_flight_price_regression` listed in the Airflow Webserver.
- [ ] **DAG Graph & Run:** Capture the 6-task dependency graph (`validate_data` → `save_model_artifact`) and a successful DAG run if executed.

## 7. Jenkins CI/CD (`Pending` — Requires Jenkins controller)
- [ ] **Pipeline Stages:** Capture the Jenkins Stage View showing `Checkout`, `Environment Setup`, `Code Quality`, `Automated Tests`, `Docker Build`, and `Deployment`.
- [ ] **Test Results:** Capture JUnit test results (`8 passed` + `3 passed`).
