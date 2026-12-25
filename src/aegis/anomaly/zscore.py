import numpy as np
import pandas as pd


def detect_return_anomalies(
    returns: pd.Series,
    window: int = 60,
    threshold: float = 3.0
) -> pd.DataFrame:
    """Detect unusual returns using trailing Z-scores."""

    if window < 2:
        raise ValueError("Window must be at least 2.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive and finite.")

    if len(returns) <= window:
        raise ValueError("Insufficient return observations.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Returns must be chronological.")

    if returns.index.has_duplicates:
        raise ValueError("Duplicate return observations.")

    rolling_mean = (
        returns.rolling(window).mean().shift(1)
    )

    rolling_std = (
        returns.rolling(window).std(ddof=1).shift(1)
    )

    z_score = (
        (returns - rolling_mean)
        / rolling_std.replace(0, np.nan)
    )

    result = pd.DataFrame({
        "return": returns,
        "rolling_mean": rolling_mean,
        "rolling_volatility": rolling_std,
        "z_score": z_score
    })

    result["is_anomaly"] = (
        z_score.abs() > threshold
    ).astype("boolean")

    result.loc[
        z_score.isna(), "is_anomaly"
    ] = pd.NA

    result["severity"] = z_score.abs()

    return result