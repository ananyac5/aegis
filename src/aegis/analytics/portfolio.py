import numpy as np
import pandas as pd


def validate_weights(
    weights: pd.Series,
    returns: pd.DataFrame
) -> pd.Series:
    """Validate and align long-only portfolio weights."""

    if weights.index.has_duplicates:
        raise ValueError("Duplicate portfolio assets.")

    if returns.columns.has_duplicates:
        raise ValueError("Duplicate return columns.")

    if set(weights.index) != set(returns.columns):
        raise ValueError("Weights must match return assets.")

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Weights must be finite.")

    if (weights < 0).any():
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    return weights.reindex(returns.columns)


def portfolio_returns(
    returns: pd.DataFrame,
    weights: pd.Series
) -> pd.Series:
    """Calculate daily constant-weight portfolio returns."""

    weights = validate_weights(weights, returns)

    return returns @ weights


def portfolio_expected_return(
    returns: pd.DataFrame,
    weights: pd.Series
) -> float:
    """Estimate expected daily portfolio return."""

    weights = validate_weights(weights, returns)

    return float(weights @ returns.mean())


def portfolio_variance(
    returns: pd.DataFrame,
    weights: pd.Series
) -> float:
    """Calculate portfolio variance using covariance."""

    weights = validate_weights(weights, returns)

    covariance = returns.cov(ddof=1)

    return float(
        weights.T @ covariance @ weights
    )


def portfolio_volatility(
    returns: pd.DataFrame,
    weights: pd.Series,
    trading_days: int = 252
) -> float:
    """Estimate annualized portfolio volatility."""

    variance = portfolio_variance(returns, weights)

    return float(np.sqrt(variance * trading_days))