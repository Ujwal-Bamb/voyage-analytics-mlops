"""Safe model loading and prediction utilities for the Flask REST API."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ARTIFACT_PATH = REPO_ROOT / "api" / "artifacts" / "flight_price_pipeline.pkl"


def resolve_trusted_artifact_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the trusted server-side model artifact path (never from user input)."""
    raw_path = explicit_path or os.getenv("FLIGHT_PRICE_MODEL_PATH") or DEFAULT_ARTIFACT_PATH
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


class FlightPriceModelManager:
    """Loads the complete fitted pipeline once and serves predictions safely."""

    def __init__(
        self,
        artifact_path: str | Path | None = None,
        model_version: str | None = None,
    ) -> None:
        self.artifact_path = resolve_trusted_artifact_path(artifact_path)
        self.model_version = model_version or os.getenv("MODEL_VERSION", "local_pipeline")
        self._pipeline: Any = None
        self.load_error: str | None = None
        self.load()

    def load(self) -> bool:
        """Load the joblib pipeline if present and valid."""
        self._pipeline = None
        self.load_error = None

        if not self.artifact_path.is_file():
            self.load_error = (
                "Model artifact is missing. Generate it by running: "
                "python -m src.train_regression"
            )
            return False

        try:
            loaded = joblib.load(self.artifact_path)
        except Exception:
            self.load_error = "Model artifact could not be loaded (corrupt or incompatible)."
            return False

        if not hasattr(loaded, "predict"):
            self.load_error = "Loaded artifact does not expose a .predict() method."
            return False

        self._pipeline = loaded
        return True

    @property
    def is_available(self) -> bool:
        """Return True if the artifact file exists and the pipeline is loaded."""
        return self._pipeline is not None

    def get_health_info(self) -> dict[str, Any]:
        """Return sanitized model status metadata for /health."""
        return {
            "model_available": self.artifact_path.is_file(),
            "model_loaded": self.is_available,
            "model_version": self.model_version,
        }

    def predict(self, input_df: pd.DataFrame) -> float:
        """Run inference using the single complete preprocessing-plus-model pipeline."""
        if not self.is_available:
            raise RuntimeError(self.load_error or "Model pipeline is not loaded.")

        prediction = self._pipeline.predict(input_df)
        return float(prediction[0])
