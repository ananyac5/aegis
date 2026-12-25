import pandas as pd

from sqlalchemy import text
from aegis.database.connection import get_engine


def get_market_data(
    ticker: str,
    start: str,
    end: str
) -> pd.DataFrame:
    """Retrieve historical market data for an asset."""

    query = text("""
        SELECT *
        FROM market_prices
        WHERE ticker = :ticker
          AND date >= :start
          AND date < :end
        ORDER BY date;
    """)

    engine = get_engine()

    try:
        with engine.connect() as connection:
            data = pd.read_sql(
                query,
                connection,
                params={
                    "ticker": ticker.strip().upper(),
                    "start": start,
                    "end": end
                },
                parse_dates=["date"]
            )
    finally:
        engine.dispose()

    return data


def get_price_matrix(
    start: str,
    end: str
) -> pd.DataFrame:
    """Retrieve adjusted closing prices across all assets."""

    query = text("""
        SELECT date, ticker, adj_close
        FROM market_prices
        WHERE date >= :start
          AND date < :end
        ORDER BY date, ticker;
    """)

    engine = get_engine()

    try:
        with engine.connect() as connection:
            data = pd.read_sql(
                query,
                connection,
                params={
                    "start": start,
                    "end": end
                },
                parse_dates=["date"]
            )
    finally:
        engine.dispose()

    return data.pivot(
        index="date",
        columns="ticker",
        values="adj_close"
    ).sort_index()