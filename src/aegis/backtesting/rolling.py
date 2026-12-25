import numpy as np
import pandas as pd

from aegis.risk.value_at_risk import (
    historical_var,
    parametric_var
)

from aegis.risk.student_t import student_t_risk


def rolling_var_backtest(
    returns: pd.Series,
    confidence: float = 0.95,
    window: int = 252,
    model: str = "historical"
) -> pd.DataFrame:
    """Evaluate one-day VaR forecasts using trailing data."""

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if window < 2:
        raise ValueError("Window must be at least 2.")

    if len(returns) <= window:
        raise ValueError("Insufficient observations.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Returns must be chronological.")

    if returns.index.has_duplicates:
        raise ValueError("Duplicate return observations.")

    if model not in ["historical", "normal", "student_t"]:
        raise ValueError("Unsupported risk model.")

    records = []

    for i in range(window, len(returns)):

        training = returns.iloc[i-window:i]
        actual = float(returns.iloc[i])

        if model == "historical":
            forecast = historical_var(
                training, confidence
            )

        elif model == "normal":
            forecast = parametric_var(
                training, confidence
            )

        else:
            forecast = student_t_risk(
                training, confidence
            )["var"]

        records.append({
            "date": returns.index[i],
            "actual_return": actual,
            "actual_loss": -actual,
            "forecast_var": forecast,
            "breach": -actual > forecast,
            "model": model,
            "confidence": confidence
        })

    return pd.DataFrame(records).set_index("date")