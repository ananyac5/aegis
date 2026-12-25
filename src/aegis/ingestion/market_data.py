import pandas as pd
import yfinance as yf
from aegis.ingestion.validation import validate_market_data


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL",
    "JPM", "V", "CRWD", "SPY", "GLD", "TLT"
]


def fetch_market_data(
    ticker: str,
    start: str,
    end: str
) -> pd.DataFrame:
    """Retrieve historical daily market data."""

    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if data.empty:
        raise ValueError(f"No market data found for {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()

    data.columns = [
        column.lower().replace(" ", "_")
        for column in data.columns
    ]

    data.insert(0, "ticker", ticker)

    validate_market_data(data)

    return data

def fetch_multiple_assets(
    tickers: list[str],
    start: str,
    end: str
) -> pd.DataFrame:
    """Retrieve and combine market data for multiple assets."""

    if not tickers:
        raise ValueError("Ticker list cannot be empty.")

    tickers = list(dict.fromkeys(
        ticker.strip().upper() for ticker in tickers
    ))

    datasets = []

    for ticker in tickers:
        print(f"Fetching {ticker}...")

        data = fetch_market_data(ticker, start, end)
        datasets.append(data)

    combined = pd.concat(datasets, ignore_index=True)

    combined = combined.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    validate_market_data(combined)

    return combined