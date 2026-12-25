import numpy as np
import pandas as pd
import pytest

from aegis.stress.historical import (
    maximum_drawdown,
    stress_test,
    run_historical_scenarios
)


@pytest.fixture
def sample_returns():
    return pd.Series(
        [0.10, -0.20, 0.05, -0.10, 0.03],
        index=pd.date_range("2024-01-01", periods=5)
    )


def test_maximum_drawdown():
    returns = pd.Series([0.10, -0.20])

    assert maximum_drawdown(returns) == pytest.approx(0.20)


def test_positive_returns():
    returns = pd.Series([0.01, 0.02, 0.03])

    assert maximum_drawdown(returns) == pytest.approx(0.0)


def test_initial_loss():
    returns = pd.Series([-0.20, 0.10])

    assert maximum_drawdown(returns) == pytest.approx(0.20)


def test_cumulative_return(sample_returns):
    result = stress_test(
        sample_returns,
        "2024-01-01",
        "2024-01-05"
    )

    expected = (1 + sample_returns).prod() - 1

    assert result["cumulative_return"] == pytest.approx(expected)


def test_profit_loss(sample_returns):
    result = stress_test(
        sample_returns,
        "2024-01-01",
        "2024-01-05",
        portfolio_value=100000
    )

    assert result["profit_loss"] == pytest.approx(
        result["cumulative_return"] * 100000
    )


def test_ending_value(sample_returns):
    result = stress_test(
        sample_returns,
        "2024-01-01",
        "2024-01-05"
    )

    assert result["ending_value"] == pytest.approx(
        100000 + result["profit_loss"]
    )


def test_scenario_observations(sample_returns):
    result = stress_test(
        sample_returns,
        "2024-01-02",
        "2024-01-04"
    )

    assert result["observations"] == 3


def test_invalid_portfolio_value(sample_returns):
    with pytest.raises(ValueError, match="positive"):
        stress_test(
            sample_returns,
            "2024-01-01",
            "2024-01-05",
            portfolio_value=-100000
        )


def test_invalid_dates(sample_returns):
    with pytest.raises(ValueError, match="Start date"):
        stress_test(
            sample_returns,
            "2024-01-05",
            "2024-01-01"
        )


def test_insufficient_observations(sample_returns):
    with pytest.raises(ValueError, match="Insufficient"):
        stress_test(
            sample_returns,
            "2024-01-01",
            "2024-01-01"
        )


def test_nonfinite_returns(sample_returns):
    sample_returns.iloc[0] = np.inf

    with pytest.raises(ValueError, match="finite"):
        stress_test(
            sample_returns,
            "2024-01-01",
            "2024-01-05"
        )


def test_historical_scenarios():
    dates = pd.bdate_range("2020-01-01", "2024-12-31")
    returns = pd.Series(0.001, index=dates)

    result = run_historical_scenarios(returns)

    assert len(result) == 3
    assert (result["maximum_drawdown"] == 0).all()