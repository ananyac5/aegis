import numpy as np
import pandas as pd


def calculate_return_matrix(
    prices: pd.DataFrame
) -> pd.DataFrame:
    """Calculate aligned daily returns across assets."""

    if prices.empty:
        raise ValueError("Price matrix cannot be empty.")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Prices contain non-finite values.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Prices must be chronological.")

    if prices.index.has_duplicates:
        raise ValueError("Duplicate trading dates.")

    returns = prices.pct_change(fill_method=None).dropna()

    if len(returns) < 2:
        raise ValueError("Insufficient return observations.")

    return returns


def covariance_matrix(
    returns: pd.DataFrame
) -> pd.DataFrame:
    """Calculate sample covariance between asset returns."""

    return returns.cov(ddof=1)


def correlation_matrix(
    returns: pd.DataFrame
) -> pd.DataFrame:
    """Calculate Pearson correlation between assets."""

    return returns.corr(method="pearson")


def annualized_covariance(
    returns: pd.DataFrame,
    trading_days: int = 252
) -> pd.DataFrame:
    """Estimate annualized asset covariance."""

    return covariance_matrix(returns) * trading_days