"""Thin Streamlit adapter over src.recommendation (no algorithm duplication)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import load_dataset, resolve_dataset_path
from src.recommendation import (
    HotelRecommender,
    load_clean_hotels,
    load_flight_destinations,
)


def load_recommender_and_datasets(
    hotels_path: str | Path | None = None,
    flights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load validated hotels and flight datasets and initialize HotelRecommender."""
    hotels_df = load_clean_hotels(hotels_path=hotels_path)
    flight_dests_df = load_flight_destinations(flights_path=flights_path)

    full_flights_path = resolve_dataset_path(
        "flights.csv", env_var="FLIGHTS_CSV_PATH", explicit_path=flights_path
    )
    flights_df = load_dataset(full_flights_path, dataset_name="flights.csv")

    recommender = HotelRecommender(hotels_df=hotels_df, flights_df=flight_dests_df)
    return {
        "recommender": recommender,
        "hotels_df": hotels_df,
        "flights_df": flights_df,
    }


def get_non_identifying_user_options(
    hotels_df: pd.DataFrame,
    max_users: int = 40,
) -> dict[str, int]:
    """Build non-identifying traveler labels mapped to userCode for UI selection."""
    counts = hotels_df["userCode"].value_counts()
    options: dict[str, int] = {
        "New / Unseen Traveler (Cold Start)": -999,
    }
    for idx, (user_code, count) in enumerate(counts.head(max_users).items(), start=1):
        label = f"Traveler Profile #{idx:02d} ({int(count)} hotel bookings)"
        options[label] = int(user_code)
    return options


def get_recommendations_for_ui(
    recommender: HotelRecommender,
    user_code: int,
    top_k: int = 5,
    preferred_place: str | None = None,
    max_price: float | None = None,
    target_days: int | None = None,
    use_popularity_only: bool = False,
) -> pd.DataFrame:
    """Delegate recommendation generation to HotelRecommender and format for UI."""
    place_arg = None if not preferred_place or preferred_place == "Any" else preferred_place
    if use_popularity_only:
        recs = recommender.recommend_popular(
            top_k=top_k,
            place=place_arg,
            max_price=max_price,
        )
    else:
        recs = recommender.recommend_for_user(
            user_code=user_code,
            top_k=top_k,
            preferred_place=place_arg,
            max_price=max_price,
            target_days=target_days,
        )

    if recs.empty:
        return recs

    formatted = recs.copy()
    formatted.insert(0, "Rank", range(1, len(formatted) + 1))
    formatted = formatted.rename(
        columns={
            "name": "Hotel",
            "place": "Destination",
            "nightly_price": "Nightly Price",
            "avg_stay_days": "Avg Stay (Days)",
            "booking_count": "Historical Bookings",
            "recommendation_score": "Score",
            "reason": "Why Recommended",
        }
    )
    formatted["Avg Stay (Days)"] = formatted["Avg Stay (Days)"].round(2)
    return formatted
