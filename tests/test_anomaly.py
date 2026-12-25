import numpy as np
import pandas as pd
import pytest

from aegis.anomaly.zscore import detect_return_anomalies


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(0, 0.01, 200))


def test_output_length(sample_returns):
    result = detect_return_anomalies(sample_returns)

    assert len(result) == len(sample_returns)


def test_warmup_period(sample_returns):
    result = detect_return_anomalies(
        sample_returns, window=60
    )

    assert result["is_anomaly"].iloc[:60].isna().all()
    assert result["is_anomaly"].iloc[60:].notna().all()


def test_positive_anomaly(sample_returns):
    sample_returns.iloc[100] = 0.20

    result = detect_return_anomalies(sample_returns)

    assert bool(result["is_anomaly"].iloc[100])


def test_negative_anomaly(sample_returns):
    sample_returns.iloc[100] = -0.20

    result = detect_return_anomalies(sample_returns)

    assert bool(result["is_anomaly"].iloc[100])


def test_no_lookahead_bias(sample_returns):
    original = detect_return_anomalies(sample_returns)

    modified = sample_returns.copy()
    modified.iloc[100] = 0.50

    updated = detect_return_anomalies(modified)

    assert original["rolling_mean"].iloc[100] == pytest.approx(
        updated["rolling_mean"].iloc[100]
    )

    assert original["rolling_volatility"].iloc[100] == pytest.approx(
        updated["rolling_volatility"].iloc[100]
    )


def test_zero_volatility():
    returns = pd.Series([0.01] * 100)

    result = detect_return_anomalies(returns)

    assert result["is_anomaly"].isna().all()


def test_invalid_window(sample_returns):
    with pytest.raises(ValueError, match="Window"):
        detect_return_anomalies(sample_returns, window=1)


def test_invalid_threshold(sample_returns):
    with pytest.raises(ValueError, match="Threshold"):
        detect_return_anomalies(sample_returns, threshold=-1)


def test_insufficient_observations():
    returns = pd.Series([0.01, 0.02])

    with pytest.raises(ValueError, match="Insufficient"):
        detect_return_anomalies(returns)


def test_nonfinite_returns(sample_returns):
    sample_returns.iloc[10] = np.inf

    with pytest.raises(ValueError, match="finite"):
        detect_return_anomalies(sample_returns)