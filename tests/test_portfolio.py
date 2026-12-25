import numpy as np
import pandas as pd
import pytest

from aegis.analytics.portfolio import (
    validate_weights,
    portfolio_returns,
    portfolio_expected_return,
    portfolio_variance,
    portfolio_volatility
)


@pytest.fixture
def sample_returns():
    return pd.DataFrame({
        "A": [0.01, -0.02, 0.03],
        "B": [-0.01, 0.02, -0.03]
    })


@pytest.fixture
def sample_weights():
    return pd.Series({"A": 0.5, "B": 0.5})


def test_portfolio_returns(sample_returns, sample_weights):
    result = portfolio_returns(
        sample_returns, sample_weights
    )

    np.testing.assert_allclose(result, [0, 0, 0])


def test_expected_return(sample_returns, sample_weights):
    result = portfolio_expected_return(
        sample_returns, sample_weights
    )

    assert result == pytest.approx(0.0)


def test_portfolio_variance(sample_returns, sample_weights):
    result = portfolio_variance(
        sample_returns, sample_weights
    )

    assert result == pytest.approx(0.0)


def test_portfolio_volatility(sample_returns, sample_weights):
    result = portfolio_volatility(
        sample_returns, sample_weights
    )

    assert result == pytest.approx(0.0)


def test_single_asset_variance(sample_returns):
    returns = sample_returns[["A"]]
    weights = pd.Series({"A": 1.0})

    result = portfolio_variance(returns, weights)

    assert result == pytest.approx(
        returns["A"].var(ddof=1)
    )


def test_invalid_weight_sum(sample_returns):
    weights = pd.Series({"A": 0.4, "B": 0.4})

    with pytest.raises(ValueError, match="sum to 1"):
        validate_weights(weights, sample_returns)


def test_negative_weights(sample_returns):
    weights = pd.Series({"A": 1.2, "B": -0.2})

    with pytest.raises(ValueError, match="negative"):
        validate_weights(weights, sample_returns)


def test_mismatched_assets(sample_returns):
    weights = pd.Series({"A": 0.5, "C": 0.5})

    with pytest.raises(ValueError, match="match"):
        validate_weights(weights, sample_returns)


def test_weight_alignment(sample_returns):
    weights = pd.Series({"B": 0.3, "A": 0.7})

    result = portfolio_returns(
        sample_returns, weights
    )

    expected = (
        sample_returns["A"] * 0.7
        + sample_returns["B"] * 0.3
    )

    np.testing.assert_allclose(result, expected)