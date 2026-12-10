"""Automated Flask REST API tests using temporary artifacts (no external server)."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from api.app import create_app
from src.train_regression import build_flight_price_pipeline


def _create_dummy_artifact(path):
    df = pd.DataFrame(
        {
            "from": ["Recife (PE)", "Brasilia (DF)"],
            "to": ["Florianopolis (SC)", "Recife (PE)"],
            "flightType": ["firstClass", "economic"],
            "time": [1.76, 1.20],
            "distance": [676.53, 450.0],
            "agency": ["FlyingDrops", "Rainbow"],
            "date": ["12/15/2026", "10/03/2019"],
        }
    )
    y = pd.Series([1434.38, 480.0])
    pipe = build_flight_price_pipeline(LinearRegression())
    pipe.fit(df, y)
    joblib.dump(pipe, path)
    return path


VALID_PAYLOAD = {
    "from": "Recife (PE)",
    "to": "Florianopolis (SC)",
    "flightType": "firstClass",
    "time": 1.76,
    "distance": 676.53,
    "agency": "FlyingDrops",
    "date": "12/15/2026",
}


def test_health_with_valid_and_missing_artifact(tmp_path):
    model_file = _create_dummy_artifact(tmp_path / "model.pkl")
    app_ok = create_app(model_path=model_file)
    resp_ok = app_ok.test_client().get("/health")
    assert resp_ok.status_code == 200
    body_ok = resp_ok.get_json()
    assert body_ok["status"] == "ok"
    assert body_ok["model_loaded"] is True

    app_missing = create_app(model_path=tmp_path / "does_not_exist.pkl")
    resp_missing = app_missing.test_client().get("/health")
    assert resp_missing.status_code == 503
    body_missing = resp_missing.get_json()
    assert body_missing["model_loaded"] is False


def test_predict_valid_and_validation_errors(tmp_path):
    model_file = _create_dummy_artifact(tmp_path / "model.pkl")
    client = create_app(model_path=model_file).test_client()

    # Valid request
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert isinstance(data["predicted_price"], float)
    assert "model_version" in data

    # Missing required field -> 422
    missing_payload = dict(VALID_PAYLOAD)
    missing_payload.pop("distance")
    assert client.post("/predict", json=missing_payload).status_code == 422

    # Invalid field type / negative value -> 422
    bad_val = dict(VALID_PAYLOAD, distance=-10)
    assert client.post("/predict", json=bad_val).status_code == 422

    # Invalid categorical value -> 422
    bad_cat = dict(VALID_PAYLOAD, flightType="superJet")
    assert client.post("/predict", json=bad_cat).status_code == 422

    # Unexpected extra field -> 422
    extra_payload = dict(VALID_PAYLOAD, unexpected="value")
    assert client.post("/predict", json=extra_payload).status_code == 422

    # Empty JSON -> 400
    assert client.post("/predict", json={}).status_code == 400

    # Malformed JSON -> 400
    assert (
        client.post("/predict", data="{bad json", content_type="application/json").status_code
        == 400
    )


def test_predict_missing_and_corrupt_artifact(tmp_path):
    # Missing artifact -> 503
    client_missing = create_app(model_path=tmp_path / "missing.pkl").test_client()
    assert client_missing.post("/predict", json=VALID_PAYLOAD).status_code == 503

    # Corrupt artifact -> 503
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"not a valid pickle")
    client_corrupt = create_app(model_path=corrupt).test_client()
    resp = client_corrupt.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 503
    assert "not a valid pickle" not in resp.get_data(as_text=True)
