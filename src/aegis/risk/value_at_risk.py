import numpy as np
import pandas as pd

from scipy.stats import norm


def validate_risk_inputs(
    returns: pd.Series,
    confidence: float
) -> pd.Series:
    """Validate inputs for statistical risk estimation."""

    if not 0 < confidence < 1:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    returns = returns.dropna()

    if len(returns) < 2:
        raise ValueError(
            "Insufficient return observations."
        )

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError(
            "Returns must be finite."
        )

    return returns


def historical_var(
    returns: pd.Series,
    confidence: float = 0.95
) -> float:
    """Estimate historical Value at Risk."""

    returns = validate_risk_inputs(
        returns, confidence
    )

    quantile = np.quantile(
        returns, 1 - confidence
    )

    return float(-quantile)


def parametric_var(
    returns: pd.Series,
    confidence: float = 0.95
) -> float:
    """Estimate VaR assuming normally distributed returns."""

    returns = validate_risk_inputs(
        returns, confidence
    )

    mean = returns.mean()
    volatility = returns.std(ddof=1)

    z_score = norm.ppf(confidence)

    return float(z_score * volatility - mean)


def dollar_var(
    var: float,
    portfolio_value: float
) -> float:
    """Convert fractional VaR into monetary exposure."""

    if not np.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError(
            "Portfolio value must be finite and positive."
        )

    if not np.isfinite(var):
        raise ValueError("VaR must be finite.")

    return float(var * portfolio_value)