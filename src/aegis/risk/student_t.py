import numpy as np
import pandas as pd

from scipy.stats import t
from scipy.optimize import minimize

from aegis.risk.value_at_risk import validate_risk_inputs


def fit_student_t(
    returns: pd.Series
) -> dict[str, float]:

    returns = validate_risk_inputs(returns, 0.95)

    values = returns.to_numpy()

    center = float(values.mean())
    volatility = float(values.std(ddof=1))

    if volatility <= 0:
        raise ValueError("Returns must have positive volatility.")

    standardized = (values - center) / volatility

    def negative_log_likelihood(parameters):

        df, location, log_scale = parameters
        scale = np.exp(log_scale)

        return float(
            -t.logpdf(
                standardized,
                df,
                loc=location,
                scale=scale
            ).sum()
        )

    bounds = [
        (2.01, 500.0),
        (None, None),
        (-10.0, 5.0)
    ]

    result = minimize(
        negative_log_likelihood,
        x0=[5.0, 0.0, np.log(0.8)],
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 1000,
            "maxls": 50,
            "ftol": 1e-9
        }
    )

    if not result.success or not np.isfinite(result.fun):

        candidates = []

        for initial_df in [3.0, 10.0, 30.0]:

            attempt = minimize(
                negative_log_likelihood,
                x0=[
                    initial_df,
                    0.0,
                    np.log(0.8)
                ],
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": 1000,
                    "ftol": 1e-9
                }
            )

            if attempt.success and np.isfinite(attempt.fun):
                candidates.append(attempt)

        if not candidates:
            raise ValueError(
                "Student's t optimization failed."
            )

        result = min(
            candidates,
            key=lambda candidate: candidate.fun
        )

    df, location, log_scale = result.x

    return {
        "degrees_of_freedom": float(df),
        "location": float(
            center + location * volatility
        ),
        "scale": float(
            np.exp(log_scale) * volatility
        )
    }


def student_t_risk(
    returns: pd.Series,
    confidence: float = 0.95
) -> dict[str, float]:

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