import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app

EXAMPLE = json.loads(Path(__file__).with_name("frontend").joinpath("example.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_and_batch(client):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    prediction = response.json()
    assert set(prediction) == {"prediction", "churn_probability"}
    assert 0 <= prediction["churn_probability"] <= 1
    assert prediction["prediction"] == ("Yes" if prediction["churn_probability"] > 0.5 else "No")

    missing = {**EXAMPLE, "TotalCharges": None}
    single = client.post("/predict", json=missing)
    assert single.status_code == 200
    batch = client.post("/batch_predict", json={"items": [EXAMPLE, missing]})
    assert batch.status_code == 200
    assert batch.json() == {"predictions": [prediction, single.json()]}


@pytest.mark.parametrize("payload", [
    {**EXAMPLE, "tenure": -1},
    {**EXAMPLE, "tenure": 2.5},
    {**EXAMPLE, "tenure": True},
    {**EXAMPLE, "MonthlyCharges": "70.5"},
    {**EXAMPLE, "TotalCharges": ""},
    {**EXAMPLE, "TotalCharges": -1},
    {**EXAMPLE, "Contract": "Weekly"},
    {**EXAMPLE, "Churn": "Yes"},
    {**EXAMPLE, "customerID": "demo"},
    {k: v for k, v in EXAMPLE.items() if k != "TotalCharges"},
])
def test_invalid_single(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("items", [[], [EXAMPLE] * 101, [{**EXAMPLE, "Contract": "Weekly"}]])
def test_invalid_batch(client, items):
    assert client.post("/batch_predict", json={"items": items}).status_code == 422


def test_browser_preflight(client):
    response = client.options("/predict", headers={
        "Origin": "http://localhost:8080",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8080"
