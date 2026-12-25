import numpy as np
import pandas as pd


def simple_returns(prices: pd.Series) -> pd.Series:
    """Calculate simple returns from historical prices."""
    return prices.pct_change(fill_method=None)


def log_returns(prices: pd.Series) -> pd.Series:
    """Calculate logarithmic returns from historical prices."""
    return np.log(prices / prices.shift(1))


def daily_volatility(returns: pd.Series) -> float:
    """Calculate the sample standard deviation of returns."""
    return float(returns.std(ddof=1))


def annualized_volatility(
    returns: pd.Series,
    trading_days: int = 252
) -> float:
    """Estimate annualized volatility from daily returns."""
    return daily_volatility(returns) * np.sqrt(trading_days)