from fastapi import FastAPI, HTTPException
from sqlalchemy import text

from aegis.database.connection import get_engine
from aegis.database.repository import get_market_data

import numpy as np

from aegis.analytics.returns import (
    simple_returns,
    daily_volatility,
    annualized_volatility
)

import pandas as pd

from datetime import date
from pydantic import BaseModel

from aegis.database.repository import get_price_matrix

from aegis.analytics.statistics import (
    calculate_return_matrix
)

from aegis.analytics.portfolio import (
    portfolio_returns,
    portfolio_expected_return,
    portfolio_variance,
    portfolio_volatility
)


from pydantic import Field

from aegis.risk.value_at_risk import (
    historical_var,
    parametric_var
)

from aegis.risk.expected_shortfall import (
    historical_es,
    parametric_es
)

from aegis.risk.monte_carlo import monte_carlo_risk
from aegis.risk.student_t import student_t_risk

from fastapi import Query

from aegis.anomaly.zscore import detect_return_anomalies

from aegis.stress.historical import run_historical_scenarios

from typing import Literal

from aegis.backtesting.rolling import rolling_var_backtest
from aegis.backtesting.evaluation import evaluate_backtest

app = FastAPI(
    title="AEGIS",
    description=(
        "Market and Risk Analytics Engine "
        "for quantitative financial analysis."
    ),
    version="1.0.0"
)


@app.get("/", tags=["System"])
def root():
    return {
        "name": "AEGIS",
        "description": "Market and Risk Analytics Engine",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health", tags=["System"])
def health_check():
    engine = get_engine()

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected"
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )

    finally:
        engine.dispose()


@app.get("/assets", tags=["Market Data"])
def list_assets():
    engine = get_engine()

    try:
        with engine.connect() as connection:
            rows = connection.execute(text("""
                SELECT
                    ticker,
                    COUNT(*) AS observations,
                    MIN(date) AS first_date,
                    MAX(date) AS last_date
                FROM market_prices
                GROUP BY ticker
                ORDER BY ticker
            """)).mappings().all()

        return {
            "count": len(rows),
            "assets": [dict(row) for row in rows]
        }

    finally:
        engine.dispose()


@app.get("/market/{ticker}", tags=["Market Data"])
def market_data(
    ticker: str,
    start: str = "2020-01-01",
    end: str = "2025-01-01"
):
    ticker = ticker.upper()

    data = get_market_data(ticker, start, end)

    if data.empty:
        raise HTTPException(
            status_code=404,
            detail="No market data found"
        )

    return {
        "ticker": ticker,
        "observations": len(data),
        "data": data.reset_index(drop=True).to_dict(
            orient="records"
        )
    }

@app.get("/analytics/{ticker}", tags=["Analytics"])
def asset_analytics(
    ticker: str,
    start: str = "2020-01-01",
    end: str = "2025-01-01"
):
    ticker = ticker.upper()

    data = get_market_data(ticker, start, end)

    if len(data) < 3:
        raise HTTPException(
            status_code=404,
            detail="Insufficient market data"
        )

    prices = data.sort_values("date")["adj_close"]

    returns = simple_returns(prices).dropna()

    cumulative = (1 + returns).prod() - 1

    return {
        "ticker": ticker,
        "observations": len(returns),
        "mean_daily_return": float(returns.mean()),
        "daily_volatility": float(
            daily_volatility(returns)
        ),
        "annualized_volatility": float(
            annualized_volatility(returns)
        ),
        "cumulative_return": float(cumulative),
        "best_daily_return": float(returns.max()),
        "worst_daily_return": float(returns.min())
    }


class PortfolioRequest(BaseModel):
    weights: dict[str, float]
    start: date = date(2020, 1, 1)
    end: date = date(2025, 1, 1)


def prepare_portfolio(request: PortfolioRequest):

    if request.start >= request.end:
        raise HTTPException(
            status_code=422,
            detail="Start date must precede end date."
        )

    weights = pd.Series(
        request.weights, dtype=float
    )

    weights.index = weights.index.str.upper()

    prices = get_price_matrix(
        str(request.start),
        str(request.end)
    )

    missing = set(weights.index) - set(prices.columns)

    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown assets: {sorted(missing)}"
        )

    try:
        returns = calculate_return_matrix(
            prices.loc[:, weights.index]
        )

        daily = portfolio_returns(returns, weights)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return returns, weights, daily


@app.post("/portfolio", tags=["Analytics"])
def portfolio_analytics(request: PortfolioRequest):

    returns, weights, daily = prepare_portfolio(request)

    return {
        "weights": weights.to_dict(),
        "observations": len(daily),
        "mean_daily_return": float(
            portfolio_expected_return(returns, weights)
        ),
        "daily_variance": float(
            portfolio_variance(returns, weights)
        ),
        "annualized_volatility": float(
            portfolio_volatility(returns, weights)
        ),
        "cumulative_return": float(
            (1 + daily).prod() - 1
        ),
        "best_daily_return": float(daily.max()),
        "worst_daily_return": float(daily.min())
    }


class RiskRequest(PortfolioRequest):
    confidence: float = Field(
        default=0.99, gt=0, lt=1
    )
    portfolio_value: float = Field(
        default=100_000, gt=0, allow_inf_nan=False
    )
    simulations: int = Field(
        default=100_000, ge=1000, le=500_000
    )
    seed: int = Field(default=42, ge=0)


@app.post("/risk", tags=["Risk"])
def risk_analytics(request: RiskRequest):

    returns, weights, daily = prepare_portfolio(request)

    confidence = request.confidence
    capital = request.portfolio_value

    try:
        monte = monte_carlo_risk(
            returns,
            weights,
            confidence=confidence,
            simulations=request.simulations,
            seed=request.seed
        )

        student = student_t_risk(
            daily, confidence
        )

        models = {
            "historical": {
                "var": historical_var(daily, confidence),
                "expected_shortfall": historical_es(
                    daily, confidence
                )
            },
            "normal": {
                "var": parametric_var(daily, confidence),
                "expected_shortfall": parametric_es(
                    daily, confidence
                )
            },
            "monte_carlo": monte,
            "student_t": student
        }

        for result in models.values():

            result["dollar_var"] = (
                result["var"] * capital
            )

            result["dollar_expected_shortfall"] = (
                result["expected_shortfall"] * capital
            )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "weights": weights.to_dict(),
        "observations": len(daily),
        "confidence": confidence,
        "portfolio_value": capital,
        "simulations": request.simulations,
        "seed": request.seed,
        "models": models
    }


@app.get("/anomalies/{ticker}", tags=["Risk"])
def asset_anomalies(
    ticker: str,
    start: date = date(2020, 1, 1),
    end: date = date(2025, 1, 1),
    window: int = Query(default=60, ge=2, le=252),
    threshold: float = Query(default=3.0, gt=0)
):
    ticker = ticker.upper()

    if start >= end:
        raise HTTPException(
            status_code=422,
            detail="Start date must precede end date."
        )

    data = get_market_data(
        ticker, str(start), str(end)
    )

    if data.empty:
        raise HTTPException(
            status_code=404,
            detail="No market data found"
        )

    prices = (
        data.sort_values("date")
        .set_index("date")["adj_close"]
    )

    returns = simple_returns(prices).dropna()

    try:
        results = detect_return_anomalies(
            returns,
            window=window,
            threshold=threshold
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    anomalies = results[
        results["is_anomaly"].fillna(False)
    ].sort_values("severity", ascending=False)

    evaluated = int(
        results["is_anomaly"].notna().sum()
    )

    return {
        "ticker": ticker,
        "window": window,
        "threshold": threshold,
        "evaluated_observations": evaluated,
        "anomaly_count": len(anomalies),
        "anomaly_rate": (
            len(anomalies) / evaluated
            if evaluated else None
        ),
        "anomalies": anomalies.reset_index().to_dict(
            orient="records"
        )
    }

class StressRequest(PortfolioRequest):
    portfolio_value: float = Field(
        default=100_000,
        gt=0,
        allow_inf_nan=False
    )


@app.post("/stress", tags=["Risk"])
def portfolio_stress(request: StressRequest):

    returns, weights, daily = prepare_portfolio(request)

    try:
        results = run_historical_scenarios(
            daily,
            portfolio_value=request.portfolio_value
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "weights": weights.to_dict(),
        "portfolio_value": request.portfolio_value,
        "scenario_count": len(results),
        "scenarios": results.to_dict(
            orient="records"
        )
    }

class BacktestRequest(PortfolioRequest):
    confidence: float = Field(
        default=0.99, gt=0, lt=1
    )
    window: int = Field(
        default=252, ge=30, le=1000
    )
    model: Literal[
        "historical", "normal", "student_t"
    ] = "historical"


@app.post("/backtest", tags=["Backtesting"])
def portfolio_backtest(request: BacktestRequest):

    returns, weights, daily = prepare_portfolio(request)

    try:
        results = rolling_var_backtest(
            daily,
            confidence=request.confidence,
            window=request.window,
            model=request.model
        )

        metrics = evaluate_backtest(results)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    return {
        "weights": weights.to_dict(),
        "model": request.model,
        "confidence": request.confidence,
        "window": request.window,
        "metrics": metrics,
        "breaches": results[
            results["breach"]
        ].reset_index().to_dict(orient="records")
    }