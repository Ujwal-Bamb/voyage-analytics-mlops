"""Hotel Recommendation System for Voyage Analytics.

Combines:
1. Popularity-based baseline recommendations.
2. User-preference signals from historical hotel and flight bookings.
3. Multi-signal ranking with transparent explanations and cold-start handling.

Note: The source dataset contains 9 distinct hotels (each mapped 1-to-1 to a city
and nightly price) and no explicit ratings or reviews. Recommendations reflect
historical booking patterns and travel constraints, not inferred user sentiment.

Usage (from repository root):
    python -m src.recommendation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import (
    load_dataset,
    remove_duplicates,
    resolve_dataset_path,
    validate_numeric_bounds,
)

REQUIRED_HOTEL_COLUMNS = [
    "travelCode",
    "userCode",
    "name",
    "place",
    "days",
    "price",
    "total",
    "date",
]

REQUIRED_FLIGHT_COLUMNS_SUBSET = ["userCode", "to"]


def load_clean_hotels(hotels_path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate hotels.csv, removing invalid or incomplete records."""
    csv_path = resolve_dataset_path(
        "hotels.csv",
        env_var="HOTELS_CSV_PATH",
        explicit_path=hotels_path,
    )
    df = load_dataset(
        csv_path,
        required_columns=REQUIRED_HOTEL_COLUMNS,
        dataset_name="hotels.csv",
    )
    df = df.dropna(subset=["name", "place", "userCode"]).copy()
    df, _ = remove_duplicates(df)
    df, _ = validate_numeric_bounds(
        df,
        bounds={"price": (0.01, None), "days": (1, None), "total": (0.01, None)},
    )
    df["parsed_date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_flight_destinations(
    flights_path: str | Path | None = None,
) -> pd.DataFrame | None:
    """Load minimal flight destination columns if flights.csv is available."""
    try:
        csv_path = resolve_dataset_path(
            "flights.csv",
            env_var="FLIGHTS_CSV_PATH",
            explicit_path=flights_path,
        )
        df = load_dataset(
            csv_path,
            required_columns=REQUIRED_FLIGHT_COLUMNS_SUBSET,
            dataset_name="flights.csv",
        )
        return df[["userCode", "to"]].dropna().copy()
    except FileNotFoundError:
        return None


class HotelRecommender:
    """Reusable hotel recommender for batch evaluation and Streamlit serving."""

    def __init__(
        self,
        hotels_df: pd.DataFrame,
        flights_df: pd.DataFrame | None = None,
    ) -> None:
        self.hotels_df = hotels_df.copy()
        self.flights_df = flights_df.copy() if flights_df is not None else None
        self.catalog = self._build_catalog(self.hotels_df)

    @staticmethod
    def _build_catalog(hotels_df: pd.DataFrame) -> pd.DataFrame:
        """Build a deduplicated hotel catalog with booking statistics."""
        catalog = (
            hotels_df.groupby(["name", "place"], as_index=False)
            .agg(
                nightly_price=("price", "median"),
                booking_count=("travelCode", "count"),
                avg_stay_days=("days", "mean"),
            )
            .sort_values("booking_count", ascending=False)
            .reset_index(drop=True)
        )
        max_bookings = max(float(catalog["booking_count"].max()), 1.0)
        catalog["popularity_score"] = catalog["booking_count"] / max_bookings
        return catalog

    def recommend_popular(
        self,
        top_k: int = 5,
        place: str | None = None,
        max_price: float | None = None,
    ) -> pd.DataFrame:
        """Return top-K popular hotels filtered by optional place and max_price."""
        candidates = self.catalog.copy()
        if place:
            candidates = candidates[
                candidates["place"].str.lower() == place.strip().lower()
            ]
        if max_price is not None:
            candidates = candidates[candidates["nightly_price"] <= max_price]

        if candidates.empty:
            return candidates

        recs = candidates.head(top_k).copy()
        recs["recommendation_score"] = recs["popularity_score"].round(4)
        recs["reason"] = recs.apply(
            lambda row: (
                f"Popularity baseline: {int(row['booking_count'])} historical bookings "
                f"in {row['place']} at {row['nightly_price']:.2f}/night."
            ),
            axis=1,
        )
        return recs[
            [
                "name",
                "place",
                "nightly_price",
                "avg_stay_days",
                "booking_count",
                "recommendation_score",
                "reason",
            ]
        ].reset_index(drop=True)

    def build_user_profile(self, user_code: int) -> dict[str, Any]:
        """Summarize a user's historical hotel and flight travel patterns."""
        user_hotels = self.hotels_df[self.hotels_df["userCode"] == user_code]
        flight_dest_counts: dict[str, int] = {}
        if self.flights_df is not None:
            user_flights = self.flights_df[self.flights_df["userCode"] == user_code]
            if not user_flights.empty:
                flight_dest_counts = (
                    user_flights["to"].value_counts(normalize=True).to_dict()
                )

        if user_hotels.empty and not flight_dest_counts:
            return {
                "user_code": user_code,
                "is_cold_start": True,
                "hotel_bookings": 0,
                "hotel_place_weights": {},
                "flight_dest_weights": {},
                "median_price": None,
                "avg_days": None,
                "booked_hotels": set(),
            }

        hotel_place_weights = (
            user_hotels["place"].value_counts(normalize=True).to_dict()
            if not user_hotels.empty
            else {}
        )
        return {
            "user_code": user_code,
            "is_cold_start": user_hotels.empty and not bool(flight_dest_counts),
            "hotel_bookings": int(len(user_hotels)),
            "hotel_place_weights": hotel_place_weights,
            "flight_dest_weights": flight_dest_counts,
            "median_price": (
                float(user_hotels["price"].median()) if not user_hotels.empty else None
            ),
            "avg_days": (
                float(user_hotels["days"].mean()) if not user_hotels.empty else None
            ),
            "booked_hotels": set(user_hotels["name"].unique()),
        }

    def recommend_for_user(
        self,
        user_code: int,
        top_k: int = 5,
        preferred_place: str | None = None,
        max_price: float | None = None,
        target_days: int | None = None,
    ) -> pd.DataFrame:
        """Rank hotels using popularity, destination affinity, price, and stay length."""
        profile = self.build_user_profile(user_code)
        candidates = self.catalog.copy()

        if preferred_place:
            candidates = candidates[
                candidates["place"].str.lower() == preferred_place.strip().lower()
            ]
        if max_price is not None:
            candidates = candidates[candidates["nightly_price"] <= max_price]

        if candidates.empty:
            return candidates

        if profile["is_cold_start"]:
            recs = candidates.head(top_k).copy()
            recs["recommendation_score"] = recs["popularity_score"].round(4)
            recs["reason"] = recs.apply(
                lambda r: (
                    f"Cold-start fallback (no prior history for user {user_code}): "
                    f"{int(r['booking_count'])} bookings in {r['place']} at "
                    f"{r['nightly_price']:.2f}/night."
                ),
                axis=1,
            )
            return recs[
                [
                    "name",
                    "place",
                    "nightly_price",
                    "avg_stay_days",
                    "booking_count",
                    "recommendation_score",
                    "reason",
                ]
            ].reset_index(drop=True)

        price_range = max(
            float(self.catalog["nightly_price"].max() - self.catalog["nightly_price"].min()),
            1.0,
        )
        days_range = max(
            float(self.catalog["avg_stay_days"].max() - self.catalog["avg_stay_days"].min()),
            1.0,
        )

        scores: list[float] = []
        reasons: list[str] = []

        for _, row in candidates.iterrows():
            place_name = str(row["place"])
            hotel_affinity = float(profile["hotel_place_weights"].get(place_name, 0.0))
            flight_affinity = float(profile["flight_dest_weights"].get(place_name, 0.0))
            dest_score = 0.65 * hotel_affinity + 0.35 * flight_affinity

            if profile["median_price"] is not None:
                price_diff = abs(float(row["nightly_price"]) - profile["median_price"])
                price_score = max(0.0, 1.0 - (price_diff / price_range))
            else:
                price_score = 0.5

            ref_days = target_days if target_days is not None else profile["avg_days"]
            if ref_days is not None:
                days_diff = abs(float(row["avg_stay_days"]) - float(ref_days))
                stay_score = max(0.0, 1.0 - (days_diff / days_range))
            else:
                stay_score = 0.5

            pop_score = float(row["popularity_score"])
            combined = (
                0.40 * dest_score
                + 0.25 * price_score
                + 0.15 * stay_score
                + 0.20 * pop_score
            )
            scores.append(round(combined, 4))

            reason_parts = [f"booked {int(row['booking_count'])} times overall"]
            if hotel_affinity > 0 or flight_affinity > 0:
                reason_parts.append(f"matches user's travel history to {place_name}")
            if profile["median_price"] is not None:
                reason_parts.append(
                    f"nightly price {row['nightly_price']:.2f} vs user median {profile['median_price']:.2f}"
                )
            if target_days is not None:
                reason_parts.append(f"typical stay {row['avg_stay_days']:.1f}d (target {target_days}d)")
            reasons.append("Personalized ranking: " + "; ".join(reason_parts) + ".")

        candidates["recommendation_score"] = scores
        candidates["reason"] = reasons
        candidates = candidates.sort_values(
            ["recommendation_score", "booking_count"], ascending=[False, False]
        )
        return candidates.head(top_k)[
            [
                "name",
                "place",
                "nightly_price",
                "avg_stay_days",
                "booking_count",
                "recommendation_score",
                "reason",
            ]
        ].reset_index(drop=True)


def evaluate_temporal_holdout(
    hotels_df: pd.DataFrame,
    flights_df: pd.DataFrame | None = None,
    k: int = 3,
    max_users: int = 300,
) -> dict[str, Any]:
    """Evaluate Hit Rate@K and Precision@K on each user's latest held-out booking."""
    ordered = hotels_df.sort_values(["userCode", "parsed_date"]).copy()
    counts = ordered["userCode"].value_counts()
    eligible_users = counts[counts >= 2].index.tolist()[:max_users]

    if not eligible_users:
        return {
            "evaluated_users": 0,
            "k": k,
            "hit_rate_at_k": None,
            "precision_at_k": None,
            "evaluation_note": "Insufficient multi-booking users for holdout evaluation.",
        }

    subset = ordered[ordered["userCode"].isin(eligible_users)]
    last_indices = subset.groupby("userCode").tail(1).index
    test_holdout = subset.loc[last_indices]
    train_df = ordered.drop(index=last_indices)

    recommender = HotelRecommender(train_df, flights_df=flights_df)
    hits = 0
    for _, row in test_holdout.iterrows():
        recs = recommender.recommend_for_user(int(row["userCode"]), top_k=k)
        if row["name"] in set(recs["name"]):
            hits += 1

    hit_rate = hits / len(test_holdout)
    precision_at_k = hit_rate / k
    return {
        "evaluated_users": int(len(test_holdout)),
        "k": k,
        "hit_rate_at_k": round(float(hit_rate), 4),
        "precision_at_k": round(float(precision_at_k), 4),
        "evaluation_note": (
            "Temporal last-booking holdout across 9 distinct city-bound hotels. "
            "Bookings reflect travel destination patterns, not explicit user ratings."
        ),
    }


def main() -> None:
    """CLI entrypoint for hotel recommendation verification."""
    hotels_df = load_clean_hotels()
    flights_df = load_flight_destinations()
    recommender = HotelRecommender(hotels_df, flights_df=flights_df)

    print("=== Hotel Recommendation Verification ===")
    print(f"Loaded hotels: {len(hotels_df)} rows | Unique hotels: {len(recommender.catalog)}")

    print("\nTop 3 Popular Hotels (Baseline):")
    print(recommender.recommend_popular(top_k=3).to_string(index=False))

    sample_user = int(hotels_df["userCode"].iloc[0])
    print(f"\nTop 3 Personalized Recommendations for userCode={sample_user}:")
    print(recommender.recommend_for_user(sample_user, top_k=3).to_string(index=False))

    print("\nTop 3 Cold-Start Recommendations for unseen userCode=-999:")
    print(recommender.recommend_for_user(-999, top_k=3).to_string(index=False))

    eval_metrics = evaluate_temporal_holdout(hotels_df, flights_df=flights_df, k=3)
    print("\nTemporal Holdout Evaluation (K=3):")
    print(eval_metrics)


if __name__ == "__main__":
    main()
