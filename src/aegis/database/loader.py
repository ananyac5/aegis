import pandas as pd

from sqlalchemy import text
from aegis.database.connection import get_engine
from aegis.ingestion.validation import validate_market_data


UPSERT_QUERY = text("""
    INSERT INTO market_prices (
        ticker, date, open, high, low,
        close, adj_close, volume
    )
    VALUES (
        :ticker, :date, :open, :high, :low,
        :close, :adj_close, :volume
    )
    ON CONFLICT (ticker, date)
    DO UPDATE SET
        open = EXCLUDED.open,
        high = EXCLUDED.high,
        low = EXCLUDED.low,
        close = EXCLUDED.close,
        adj_close = EXCLUDED.adj_close,
        volume = EXCLUDED.volume;
""")


def load_market_data(data: pd.DataFrame) -> int:
    """Insert or update validated market observations."""

    data = data.copy()

    data["date"] = pd.to_datetime(data["date"]).dt.date

    validate_market_data(data)

    records = data.to_dict(orient="records")

    engine = get_engine()

    try:
        with engine.begin() as connection:
            connection.execute(UPSERT_QUERY, records)
    finally:
        engine.dispose()

    return len(records)