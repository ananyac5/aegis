import pytest

from fastapi.testclient import TestClient
from aegis.api.main import app


client = TestClient(app)


@pytest.fixture
def portfolio():
    return {
        "weights": {
            "AAPL": 0.5,
            "MSFT": 0.5
        },
        "start": "2020-01-01",
        "end": "2025-01-01"
    }


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "AEGIS"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["database"] == "connected"


def test_assets():
    response = client.get("/assets")

    assert response.status_code == 200
    assert response.json()["count"] == 10


def test_market_data():
    response = client.get("/market/AAPL")

    assert response.status_code == 200
    assert response.json()["observations"] == 1258


def test_unknown_asset():
    response = client.get("/market/INVALID")

    assert response.status_code == 404


def test_asset_analytics():
    response = client.get("/analytics/AAPL")

    assert response.status_code == 200
    assert response.json()["observations"] == 1257


def test_portfolio(portfolio):
    response = client.post("/portfolio", json=portfolio)

    assert response.status_code == 200
    assert response.json()["observations"] == 1257


def test_invalid_weights(portfolio):
    portfolio["weights"] = {"AAPL": 0.5}

    response = client.post("/portfolio", json=portfolio)

    assert response.status_code == 422


def test_risk(portfolio):
    portfolio["simulations"] = 10000

    response = client.post("/risk", json=portfolio)

    assert response.status_code == 200

    models = response.json()["models"]

    assert set(models) == {
        "historical",
        "normal",
        "monte_carlo",
        "student_t"
    }


def test_invalid_confidence(portfolio):
    portfolio["confidence"] = 1.5

    response = client.post("/risk", json=portfolio)

    assert response.status_code == 422


def test_anomalies():
    response = client.get("/anomalies/NVDA")

    assert response.status_code == 200
    assert response.json()["anomaly_count"] == 11


def test_stress(portfolio):
    response = client.post("/stress", json=portfolio)

    assert response.status_code == 200
    assert response.json()["scenario_count"] == 3


def test_backtest(portfolio):
    portfolio["model"] = "historical"
    portfolio["window"] = 252

    response = client.post("/backtest", json=portfolio)

    assert response.status_code == 200
    assert response.json()["metrics"]["observations"] == 1005


def test_invalid_dates(portfolio):
    portfolio["start"] = "2025-01-01"
    portfolio["end"] = "2020-01-01"

    response = client.post("/portfolio", json=portfolio)

    assert response.status_code == 422