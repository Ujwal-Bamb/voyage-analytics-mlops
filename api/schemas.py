"""Pydantic request/response validation schemas for the Flight Price API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

VALID_FLIGHT_TYPES = ("economic", "premium", "firstClass")
VALID_AGENCIES = ("Rainbow", "CloudFy", "FlyingDrops")


class FlightPredictionRequest(BaseModel):
    """Validated raw flight record matching src/train_regression.py schema."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_city: str = Field(..., alias="from", min_length=1, max_length=100)
    to: str = Field(..., min_length=1, max_length=100)
    flightType: Literal["economic", "premium", "firstClass"]
    time: float = Field(..., gt=0, le=24)
    distance: float = Field(..., gt=0, le=20000)
    agency: Literal["Rainbow", "CloudFy", "FlyingDrops"]
    date: str = Field(..., min_length=4, max_length=32)

    @field_validator("from_city", "to", "date", mode="before")
    @classmethod
    def strip_non_empty_strings(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Field must not be blank.")
            return stripped
        return value

    @field_validator("date")
    @classmethod
    def validate_parseable_date(cls, value: str) -> str:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(
                "Invalid date format. Expected a parseable date such as 'MM/DD/YYYY' or 'YYYY-MM-DD'."
            )
        # Ensure sensible year bounds
        if not isinstance(parsed.to_pydatetime(), datetime):
            raise ValueError("Invalid date value.")
        return value

    def to_dataframe(self) -> pd.DataFrame:
        """Convert validated input into a single-row DataFrame matching training columns."""
        return pd.DataFrame(
            [
                {
                    "from": self.from_city,
                    "to": self.to,
                    "flightType": self.flightType,
                    "time": float(self.time),
                    "distance": float(self.distance),
                    "agency": self.agency,
                    "date": self.date,
                }
            ]
        )
