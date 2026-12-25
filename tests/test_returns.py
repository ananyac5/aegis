import numpy as np
import pandas as pd
import pytest

from aegis.analytics.returns import (
    simple_returns,
    log_returns,
    daily_volatility,
    annualized_volatility,
)


def test_simple_returns():
    prices = pd.Series([100.0, 110.0, 99.0])
    result = simple_returns(prices)

    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(0.10)
    assert result.iloc[2] == pytest.approx(-0.10)


def test_log_returns():
    prices = pd.Series([100.0, 110.0, 99.0])
    result = log_returns(prices)

    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(np.log(1.10))
    assert result.iloc[2] == pytest.approx(np.log(0.90))


def test_daily_volatility():
    returns = pd.Series([-0.02, 0.0, 0.02])
    result = daily_volatility(returns)

    assert result == pytest.approx(0.02)


def test_annualized_volatility():
    returns = pd.Series([-0.02, 0.0, 0.02])
    result = annualized_volatility(returns)

    assert result == pytest.approx(0.02 * np.sqrt(252))


def test_constant_prices():
    prices = pd.Series([100.0, 100.0, 100.0])
    returns = simple_returns(prices)

    assert daily_volatility(returns) == pytest.approx(0.0)


def test_log_return_additivity():
    prices = pd.Series([100.0, 110.0, 99.0])
    returns = log_returns(prices)

    assert returns.sum() == pytest.approx(np.log(99 / 100))