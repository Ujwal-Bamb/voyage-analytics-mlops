"""Flask REST API for Voyage Analytics Flight Price Prediction.

Run locally from repository root:
    python -m api.app

Production WSGI server:
    gunicorn api.app:app
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from pydantic import ValidationError

from api.model_utils import FlightPriceModelManager
from api.schemas import FlightPredictionRequest


def create_app(
    model_path: str | Path | None = None,
    model_manager: FlightPriceModelManager | None = None,
) -> Flask:
    """Application factory for the Flight Price Prediction Flask API."""
    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB limit

    manager = model_manager or FlightPriceModelManager(artifact_path=model_path)
    flask_app.extensions["model_manager"] = manager

    @flask_app.get("/health")
    def health() -> tuple[Any, int]:
        info = manager.get_health_info()
        if manager.is_available:
            return jsonify({"status": "ok", **info}), 200
        return (
            jsonify(
                {
                    "status": "unavailable",
                    "error": "Model artifact is not loaded. Run 'python -m src.train_regression' to generate it.",
                    **info,
                }
            ),
            503,
        )

    @flask_app.post("/predict")
    def predict() -> tuple[Any, int]:
        if not manager.is_available:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Model service unavailable. Run 'python -m src.train_regression' to generate the model artifact.",
                    }
                ),
                503,
            )

        if not request.is_json:
            return (
                jsonify({"status": "error", "error": "Request Content-Type must be application/json."}),
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None or not isinstance(payload, dict) or len(payload) == 0:
            return (
                jsonify({"status": "error", "error": "Request body must be a non-empty JSON object."}),
                400,
            )

        try:
            validated = FlightPredictionRequest.model_validate(payload)
        except ValidationError as exc:
            sanitized_errors = [
                {
                    "field": ".".join(str(loc) for loc in err.get("loc", ())),
                    "message": err.get("msg", "Invalid value"),
                }
                for err in exc.errors()
            ]
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Validation failed for input features.",
                        "details": sanitized_errors,
                    }
                ),
                422,
            )

        try:
            input_df = validated.to_dataframe()
            predicted_price = manager.predict(input_df)
        except Exception:
            return (
                jsonify({"status": "error", "error": "Unexpected error during prediction."}),
                500,
            )

        return (
            jsonify(
                {
                    "status": "success",
                    "predicted_price": round(predicted_price, 2),
                    "model_version": manager.model_version,
                }
            ),
            200,
        )

    return flask_app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("API_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
