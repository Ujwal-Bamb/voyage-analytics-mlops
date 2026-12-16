# Docker Containerization Documentation

## Dockerfile Architecture (`docker/Dockerfile`)
- **Base Image:** `python:3.13-slim` (matches the local Scikit-learn/Python 3.13 training environment to avoid pickle incompatibility).
- **Layer Caching:** Copies `requirements.txt` and `api/requirements.txt` before copying `src/` and `api/`.
- **Non-Root Security:** Runs under `appuser` rather than `root`.
- **WSGI Server:** Starts `api.app:app` via Gunicorn on port `5001` (`--workers 2 --timeout 60`).

## Model Artifact Handling
- If `api/artifacts/flight_price_pipeline.pkl` exists locally when building, it is included in `/app/api/artifacts/`.
- If excluded from Git, generate it beforehand (`python -m src.train_regression`) or mount it at runtime:
  ```bash
  docker run -p 5001:5001 -v "$(pwd)/api/artifacts:/app/api/artifacts:ro" voyage-analytics-api:latest
  ```

## Build, Run & Verification Commands
```bash
docker build -f docker/Dockerfile -t voyage-analytics-api:latest .
docker run -d --name voyage-api -p 5001:5001 voyage-analytics-api:latest
curl http://localhost:5001/health
curl -X POST http://localhost:5001/predict -H "Content-Type: application/json" \
  -d '{"from":"Recife (PE)","to":"Florianopolis (SC)","flightType":"firstClass","time":1.76,"distance":676.53,"agency":"FlyingDrops","date":"12/15/2026"}'
```


---

## Visual Evidence & Screenshots

### Docker Image Build
![Docker Image](screenshots/docker-image.png)
*Figure 1: Built `voyage-analytics-api:latest` Docker image.*

### Running Container
![Docker Container Running](screenshots/docker-container-running.png)
*Figure 2: Running `voyage-api` container serving Gunicorn on port `5001`.*
