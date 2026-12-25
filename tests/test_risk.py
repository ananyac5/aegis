import numpy as np
import pandas as pd
import pytest

from scipy.stats import norm

from aegis.risk.value_at_risk import (
    historical_var,
    parametric_var,
    dollar_var
)

from aegis.risk.expected_shortfall import (
    historical_es,
    parametric_es
)


@pytest.fixture
def sample_returns():
    return pd.Series([
        -0.10, -0.05, -0.02, 0.0, 0.01,
        0.02, 0.03, 0.04, 0.05, 0.06
    ])


def test_historical_var(sample_returns):
    result = historical_var(sample_returns, 0.90)

    assert result == pytest.approx(0.055)


def test_historical_es(sample_returns):
    result = historical_es(sample_returns, 0.90)

    assert result == pytest.approx(0.10)


def test_fractional_tail_es(sample_returns):
    result = historical_es(sample_returns, 0.85)

    expected = (0.10 + 0.5 * 0.05) / 1.5

    assert result == pytest.approx(expected)


def test_parametric_var(sample_returns):
    expected = (
        norm.ppf(0.95) * sample_returns.std(ddof=1)
        - sample_returns.mean()
    )

    assert parametric_var(
        sample_returns, 0.95
    ) == pytest.approx(expected)


def test_parametric_es(sample_returns):
    expected = (
        sample_returns.std(ddof=1)
        * norm.pdf(norm.ppf(0.95))
        / 0.05
        - sample_returns.mean()
    )

    assert parametric_es(
        sample_returns, 0.95
    ) == pytest.approx(expected)


def test_es_greater_than_var(sample_returns):
    assert historical_es(
        sample_returns, 0.95
    ) >= historical_var(sample_returns, 0.95)

    assert parametric_es(
        sample_returns, 0.95
    ) >= parametric_var(sample_returns, 0.95)


def test_confidence_monotonicity(sample_returns):
    assert historical_var(
        sample_returns, 0.99
    ) >= historical_var(sample_returns, 0.95)


def test_invalid_confidence(sample_returns):
    with pytest.raises(ValueError, match="Confidence"):
        historical_var(sample_returns, 1.0)


def test_insufficient_returns():
    returns = pd.Series([0.01])

    with pytest.raises(ValueError, match="Insufficient"):
        historical_var(returns)


def test_nonfinite_returns():
    returns = pd.Series([0.01, np.inf])

    with pytest.raises(ValueError, match="finite"):
        parametric_var(returns)


def test_dollar_var():
    assert dollar_var(
        0.03, 100000
    ) == pytest.approx(3000)


def test_invalid_portfolio_value():
    with pytest.raises(ValueError, match="positive"):
        dollar_var(0.03, -100000)


def test_zero_volatility():
    returns = pd.Series([0.01, 0.01, 0.01])

    assert parametric_var(
        returns
    ) == pytest.approx(-0.01)

    assert parametric_es(
        returns
    ) == pytest.approx(-0.01)