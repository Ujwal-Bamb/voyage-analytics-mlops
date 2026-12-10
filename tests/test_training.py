"""Unit tests for training and recommendation modules using lightweight fixtures."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.recommendation import HotelRecommender, evaluate_temporal_holdout
from src.train_classification import (
    build_classification_pipeline,
    evaluate_classification_predictions,
)
from src.train_regression import (
    build_flight_price_pipeline,
    evaluate_regression_predictions,
)


def test_regression_pipeline_fit_serialize_reload(tmp_path):
    train_df = pd.DataFrame(
        {
            "from": ["Recife (PE)", "Brasilia (DF)", "Natal (RN)", "Recife (PE)"],
            "to": ["Natal (RN)", "Recife (PE)", "Brasilia (DF)", "Natal (RN)"],
            "flightType": ["economic", "premium", "firstClass", "economic"],
            "time": [1.0, 1.5, 2.0, 1.1],
            "distance": [300.0, 500.0, 700.0, 320.0],
            "agency": ["Rainbow", "CloudFy", "FlyingDrops", "Rainbow"],
            "date": ["09/26/2019", "10/03/2019", "11/14/2019", "12/01/2019"],
        }
    )
    y = pd.Series([400.0, 800.0, 1400.0, 420.0])

    pipe = build_flight_price_pipeline(LinearRegression())
    pipe.fit(train_df, y)

    artifact = tmp_path / "test_pipeline.pkl"
    joblib.dump(pipe, artifact)
    reloaded = joblib.load(artifact)

    sample = train_df.iloc[[0]].copy()
    preds = reloaded.predict(sample)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (1,)
    assert isinstance(float(preds[0]), float)

    metrics = evaluate_regression_predictions(y, pipe.predict(train_df))
    assert set(metrics.keys()) == {"mae", "mse", "rmse", "r2"}


def test_classification_pipeline_and_metrics():
    X = pd.DataFrame(
        {
            "age": [25, 35, 45, 55, 28, 42],
            "company": ["4You", "Acme", "4You", "Wonka", "Acme", "Wonka"],
        }
    )
    y = pd.Series(["male", "female", "none", "male", "female", "none"])

    pipe = build_classification_pipeline(LogisticRegression(max_iter=200, random_state=42))
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == (6,)

    metrics = evaluate_classification_predictions(y, preds, labels=["female", "male", "none"])
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_hotel_recommender_popular_personalized_and_cold_start():
    hotels_df = pd.DataFrame(
        {
            "travelCode": [1, 2, 3, 4],
            "userCode": [10, 10, 20, 20],
            "name": ["Hotel K", "Hotel K", "Hotel Z", "Hotel A"],
            "place": ["Salvador (BH)", "Salvador (BH)", "Aracaju (SE)", "Florianopolis (SC)"],
            "days": [2, 3, 1, 4],
            "price": [263.41, 263.41, 60.39, 313.02],
            "total": [526.82, 790.23, 60.39, 1252.08],
            "date": ["09/26/2019", "10/03/2019", "10/10/2019", "10/17/2019"],
            "parsed_date": pd.to_datetime(["2019-09-26", "2019-10-03", "2019-10-10", "2019-10-17"]),
        }
    )
    flights_df = pd.DataFrame({"userCode": [10, 20], "to": ["Salvador (BH)", "Aracaju (SE)"]})

    rec = HotelRecommender(hotels_df=hotels_df, flights_df=flights_df)
    pop = rec.recommend_popular(top_k=2)
    assert len(pop) == 2
    assert pop.iloc[0]["name"] == "Hotel K"

    pers = rec.recommend_for_user(10, top_k=2)
    assert pers.iloc[0]["name"] == "Hotel K"
    assert "reason" in pers.columns

    cold = rec.recommend_for_user(-999, top_k=2)
    assert len(cold) == 2
    assert "Cold-start fallback" in cold.iloc[0]["reason"]

    holdout = evaluate_temporal_holdout(hotels_df, flights_df=flights_df, k=2)
    assert holdout["evaluated_users"] == 2
    assert holdout["hit_rate_at_k"] is not None
