import numpy as np
import pandas as pd

from scipy.stats import t

from aegis.risk.value_at_risk import validate_risk_inputs


def fit_student_t(
    returns: pd.Series
) -> dict[str, float]:
    """Fit a Student's t-distribution using maximum likelihood."""

    returns = validate_risk_inputs(returns, 0.95)

    if returns.std(ddof=1) == 0:
        raise ValueError("Returns must have positive volatility.")

    df, location, scale = t.fit(returns.to_numpy())

    if not np.isfinite([df, location, scale]).all():
        raise ValueError("Invalid fitted parameters.")

    if df <= 2 or scale <= 0:
        raise ValueError(
            "Fitted distribution must have finite variance "
            "and positive scale."
        )

    return {
        "degrees_of_freedom": float(df),
        "location": float(location),
        "scale": float(scale)
    }


def student_t_risk(
    returns: pd.Series,
    confidence: float = 0.95
) -> dict[str, float]:
    """Estimate VaR and ES under a fitted Student's t model."""

    returns = validate_risk_inputs(
        returns, confidence
    )

    parameters = fit_student_t(returns)

    df = parameters["degrees_of_freedom"]
    location = parameters["location"]
    scale = parameters["scale"]

    q = t.ppf(confidence, df)

    var = scale * q - location

    expected_shortfall = (
        scale
        * (df + q ** 2)
        / (df - 1)
        * t.pdf(q, df)
        / (1 - confidence)
        - location
    )

    return {
        "var": float(var),
        "expected_shortfall": float(expected_shortfall),
        **parameters
    }