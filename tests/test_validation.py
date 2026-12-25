import numpy as np
import pandas as pd
import pytest

from aegis.ingestion.validation import validate_market_data


@pytest.fixture
def valid_data():
    return pd.DataFrame({
        "ticker": ["AAPL", "AAPL"],
        "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "open": [100.0, 102.0],
        "high": [105.0, 106.0],
        "low": [98.0, 101.0],
        "close": [102.0, 104.0],
        "adj_close": [102.0, 104.0],
        "volume": [1000000, 1200000]
    })


def test_valid_data(valid_data):
    validate_market_data(valid_data)


def test_missing_columns(valid_data):
    data = valid_data.drop(columns=["close"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_market_data(data)


def test_missing_values(valid_data):
    valid_data.loc[0, "close"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        validate_market_data(valid_data)


def test_duplicate_observations(valid_data):
    data = pd.concat([valid_data, valid_data])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_market_data(data)


def test_negative_price(valid_data):
    valid_data.loc[0, "close"] = -100.0

    with pytest.raises(ValueError, match="Nonpositive"):
        validate_market_data(valid_data)


def test_negative_volume(valid_data):
    valid_data.loc[0, "volume"] = -100

    with pytest.raises(ValueError, match="Negative"):
        validate_market_data(valid_data)


def test_invalid_high_low(valid_data):
    valid_data.loc[0, "high"] = 90.0

    with pytest.raises(ValueError, match="high-low"):
        validate_market_data(valid_data)


def test_infinite_values(valid_data):
    valid_data.loc[0, "close"] = np.inf

    with pytest.raises(ValueError, match="Non-finite"):
        validate_market_data(valid_data)


def test_unsorted_dates(valid_data):
    data = valid_data.iloc[::-1]

    with pytest.raises(ValueError, match="chronological"):
        validate_market_data(data)