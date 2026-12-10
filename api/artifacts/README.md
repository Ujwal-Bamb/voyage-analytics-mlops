# API Model Artifacts

## Expected Model Artifact
- **Path:** `api/artifacts/flight_price_pipeline.pkl` (overridable via `FLIGHT_PRICE_MODEL_PATH` server environment variable; never accepted from HTTP request payloads).
- **Contents:** A single complete Scikit-learn `Pipeline` (`date_features` -> `preprocessor` -> `model`) serialized with `joblib.dump`.

## Generation Command
Run from the repository root:
```bash
python -m src.train_regression
```

## Artifact Loading Behavior
- `api/model_utils.py` (`FlightPriceModelManager`) loads the pipeline **once** at application startup via `joblib.load()` and reuses it across requests.
- Models are **never** retrained during API prediction requests, and preprocessing is **never** applied twice.

## Required Feature Schema (`POST /predict`)
JSON object with exact raw training features (no extra fields allowed):
- `from` (`str`): Departure city (e.g., `"Recife (PE)"`)
- `to` (`str`): Arrival city (e.g., `"Florianopolis (SC)"`)
- `flightType` (`"economic" | "premium" | "firstClass"`)
- `time` (`float > 0`): Flight duration in hours
- `distance` (`float > 0`): Route distance
- `agency` (`"Rainbow" | "CloudFy" | "FlyingDrops"`)
- `date` (`str`): Parseable date string (e.g., `"12/15/2026"`)

## Model Version Handling
- Reported in `/health` and `/predict` responses via `MODEL_VERSION` env var (defaults to `"local_pipeline"`).

## Missing or Corrupt Artifact Behavior
- If `flight_price_pipeline.pkl` is missing or fails to load, the Flask app starts cleanly in an unavailable state:
  - `GET /health` returns HTTP `503` with `"model_loaded": false`.
  - `POST /predict` returns HTTP `503` with instructions to run `python -m src.train_regression` (no stack traces or internal paths exposed).
