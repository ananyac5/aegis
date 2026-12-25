import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume"
}

PRICE_COLUMNS = [
    "open", "high", "low", "close", "adj_close"
]


def validate_market_data(data: pd.DataFrame) -> None:
    """Validate historical market observations."""

    missing_columns = REQUIRED_COLUMNS - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if data.duplicated(subset=["ticker", "date"]).any():
        raise ValueError("Duplicate market observations.")

    numeric_columns = PRICE_COLUMNS + ["volume"]

    if not np.isfinite(data[numeric_columns].to_numpy()).all():
        raise ValueError("Non-finite market values detected.")

    if (data[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("Nonpositive prices detected.")

    if (data["volume"] < 0).any():
        raise ValueError("Negative trading volume detected.")

    if (data["high"] < data["low"]).any():
        raise ValueError("Invalid high-low relationship.")

    if (data["high"] < data[["open", "close"]].max(axis=1)).any():
        raise ValueError("Invalid daily high price.")

    if (data["low"] > data[["open", "close"]].min(axis=1)).any():
        raise ValueError("Invalid daily low price.")

    for ticker, group in data.groupby("ticker"):
        if not group["date"].is_monotonic_increasing:
            raise ValueError(
                f"Dates are not chronological for {ticker}."
            )