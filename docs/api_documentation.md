# Flask REST API Documentation

## 1. Architecture
- **`api/app.py`:** Flask application factory (`create_app`), 1 MB `MAX_CONTENT_LENGTH` limit, JSON-only request handling, and Gunicorn/development entrypoints.
- **`api/model_utils.py`:** `FlightPriceModelManager` loads `api/artifacts/flight_price_pipeline.pkl` once at startup via `joblib.load()`, never retrains on requests, and never accepts user-supplied file paths.
- **`api/schemas.py`:** Pydantic `FlightPredictionRequest` (`extra="forbid"`) enforcing exact training feature types and bounds.

## 2. Endpoints
### `GET /health`
- **200 OK:** `{"status": "ok", "model_available": true, "model_loaded": true, "model_version": "local_pipeline"}`
- **503 Service Unavailable:** Returned when the model artifact is missing or corrupt.

### `POST /predict`
**Request Schema (all 7 fields required, no extra fields):**
```json
{
  "from": "Recife (PE)",
  "to": "Florianopolis (SC)",
  "flightType": "firstClass",
  "time": 1.76,
  "distance": 676.53,
  "agency": "FlyingDrops",
  "date": "12/15/2026"
}
```
- **200 OK:** `{"status": "success", "predicted_price": 1434.38, "model_version": "local_pipeline"}`
- **400 Bad Request:** Non-JSON `Content-Type`, empty `{}` body, or malformed JSON.
- **422 Unprocessable Entity:** Missing fields, invalid `flightType` (`economic | premium | firstClass`), invalid `agency` (`Rainbow | CloudFy | FlyingDrops`), non-positive `time`/`distance`, unparseable `date`, or unexpected extra fields.
- **503 Service Unavailable:** Model artifact missing or corrupt.
- **500 Internal Server Error:** Sanitized error without stack traces or file paths.

## 3. Running & Verification
- Run locally: `python -m api.app` (port `5001`)
- Run API tests: `python -m pytest api/tests/ -v` (**3 passed** using Flask test client).


---

## Visual Evidence & Screenshots

### Health Endpoint (`GET /health`)
![Flask API Health Endpoint](screenshots/api-health.png)
*Figure 1: `GET /health` returning HTTP `200` with `"status": "ok"` and `"model_loaded": true`.*

### Prediction Endpoint (`POST /predict`)
![Flask API Prediction Endpoint](screenshots/api-prediction.png)
*Figure 2: `POST /predict` returning a validated flight price prediction (`910.46`) from the serialized pipeline.*
