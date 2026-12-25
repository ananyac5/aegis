import numpy as np
import pandas as pd

from scipy.stats import norm
from aegis.risk.value_at_risk import validate_risk_inputs


def historical_es(
    returns: pd.Series,
    confidence: float = 0.95
) -> float:
    """Estimate empirical Expected Shortfall."""

    returns = validate_risk_inputs(
        returns, confidence
    )

    ordered = np.sort(returns.to_numpy())

    tail_size = len(ordered) * (1 - confidence)

    full_count = int(np.floor(tail_size))
    fractional = tail_size - full_count

    tail_sum = ordered[:full_count].sum()

    if fractional > 0:
        tail_sum += fractional * ordered[full_count]

    return float(-tail_sum / tail_size)


def parametric_es(
    returns: pd.Series,
    confidence: float = 0.95
) -> float:
    """Estimate ES under normally distributed returns."""

    returns = validate_risk_inputs(
        returns, confidence
    )

    mean = returns.mean()
    volatility = returns.std(ddof=1)

    z_score = norm.ppf(confidence)

    expected_shortfall = (
        volatility * norm.pdf(z_score)
        / (1 - confidence)
        - mean
    )

    return float(expected_shortfall)