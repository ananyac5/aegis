CREATE TABLE IF NOT EXISTS market_prices (
    ticker VARCHAR(20) NOT NULL,
    date DATE NOT NULL,

    open DOUBLE PRECISION NOT NULL CHECK (open > 0),
    high DOUBLE PRECISION NOT NULL CHECK (high > 0),
    low DOUBLE PRECISION NOT NULL CHECK (low > 0),
    close DOUBLE PRECISION NOT NULL CHECK (close > 0),
    adj_close DOUBLE PRECISION NOT NULL CHECK (adj_close > 0),

    volume BIGINT NOT NULL CHECK (volume >= 0),

    PRIMARY KEY (ticker, date),

    CHECK (high >= low),
    CHECK (high >= open AND high >= close),
    CHECK (low <= open AND low <= close)
);

CREATE INDEX IF NOT EXISTS idx_market_prices_date
ON market_prices (date);