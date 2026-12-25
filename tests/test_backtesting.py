import numpy as np
import pandas as pd
import pytest

from aegis.backtesting.rolling import rolling_var_backtest
from aegis.backtesting.evaluation import (
    kupiec_test,
    evaluate_backtest
)


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(42)

    return pd.Series(
        rng.normal(0.001, 0.02, 400),
        index=pd.bdate_range("2020-01-01", periods=400)
    )


def test_forecast_count(sample_returns):
    results = rolling_var_backtest(
        sample_returns, window=252
    )

    assert len(results) == 148


def test_forecast_dates(sample_returns):
    results = rolling_var_backtest(
        sample_returns, window=252
    )

    assert results.index[0] == sample_returns.index[252]


def test_no_lookahead_bias(sample_returns):
    original = rolling_var_backtest(sample_returns)

    modified = sample_returns.copy()
    modified.iloc[252] = -0.50

    updated = rolling_var_backtest(modified)

    assert original["forecast_var"].iloc[0] == pytest.approx(
        updated["forecast_var"].iloc[0]
    )


def test_breach_detection(sample_returns):
    sample_returns.iloc[252] = -0.50

    results = rolling_var_backtest(sample_returns)

    assert bool(results["breach"].iloc[0])


def test_normal_model(sample_returns):
    results = rolling_var_backtest(
        sample_returns, model="normal"
    )

    assert len(results) == 148
    assert np.isfinite(results["forecast_var"]).all()


def test_student_t_model(sample_returns):
    results = rolling_var_backtest(
        sample_returns.iloc[:257],
        model="student_t"
    )

    assert len(results) == 5
    assert np.isfinite(results["forecast_var"]).all()


def test_invalid_model(sample_returns):
    with pytest.raises(ValueError, match="Unsupported"):
        rolling_var_backtest(
            sample_returns, model="invalid"
        )


def test_invalid_confidence(sample_returns):
    with pytest.raises(ValueError, match="Confidence"):
        rolling_var_backtest(
            sample_returns, confidence=1.5
        )


def test_insufficient_observations(sample_returns):
    with pytest.raises(ValueError, match="Insufficient"):
        rolling_var_backtest(
            sample_returns, window=500
        )


def test_kupiec_expected_coverage():
    result = kupiec_test(
        breaches=10,
        observations=1000,
        confidence=0.99
    )

    assert result["p_value"] == pytest.approx(1.0)
    assert not result["reject_coverage"]


def test_kupiec_rejects_poor_coverage():
    result = kupiec_test(
        breaches=50,
        observations=1000,
        confidence=0.99
    )

    assert result["reject_coverage"]


def test_kupiec_zero_breaches():
    result = kupiec_test(
        breaches=0,
        observations=1000,
        confidence=0.99
    )

    assert np.isfinite(result["test_statistic"])
    assert 0 <= result["p_value"] <= 1


def test_backtest_evaluation(sample_returns):
    results = rolling_var_backtest(sample_returns)

    metrics = evaluate_backtest(results)

    assert metrics["observations"] == 148
    assert metrics["actual_breaches"] == results["breach"].sum()
    assert metrics["expected_breach_rate"] == pytest.approx(0.05)


def test_empty_backtest():
    with pytest.raises(ValueError, match="empty"):
        evaluate_backtest(pd.DataFrame())