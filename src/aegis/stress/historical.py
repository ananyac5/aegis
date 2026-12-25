import numpy as np
import pandas as pd


HISTORICAL_SCENARIOS = {
    "COVID-19 Market Crash": (
        "2020-02-19", "2020-03-23"
    ),
    "2022 Market Selloff": (
        "2022-01-03", "2022-10-12"
    ),
    "August 2024 Market Turbulence": (
        "2024-07-31", "2024-08-05"
    )
}


def maximum_drawdown(returns: pd.Series) -> float:
    """Calculate maximum peak-to-trough loss."""

    wealth = np.concatenate([
        [1.0],
        (1 + returns).cumprod().to_numpy()
    ])

    running_peak = np.maximum.accumulate(wealth)

    drawdowns = wealth / running_peak - 1

    return float(-drawdowns.min())


def stress_test(
    returns: pd.Series,
    start: str,
    end: str,
    portfolio_value: float = 100_000
) -> dict:

    if not np.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive and finite.")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Returns require a DatetimeIndex.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Returns must be chronological.")

    if returns.index.has_duplicates:
        raise ValueError("Duplicate return dates.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    if (returns < -1).any():
        raise ValueError("Returns cannot be below -100%.")

    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("Start date must precede end date.")

    scenario = returns.loc[start:end]

    if len(scenario) < 2:
        raise ValueError("Insufficient scenario observations.")

    cumulative = (1 + scenario).prod() - 1

    return {
        "observations": len(scenario),
        "cumulative_return": float(cumulative),
        "maximum_drawdown": maximum_drawdown(scenario),
        "worst_daily_return": float(scenario.min()),
        "annualized_volatility": float(
            scenario.std(ddof=1) * np.sqrt(252)
        ),
        "profit_loss": float(
            cumulative * portfolio_value
        ),
        "ending_value": float(
            portfolio_value * (1 + cumulative)
        )
    }


def run_historical_scenarios(
    returns: pd.Series,
    portfolio_value: float = 100_000
) -> pd.DataFrame:

    results = []

    for name, (start, end) in HISTORICAL_SCENARIOS.items():

        result = stress_test(
            returns, start, end, portfolio_value
        )

        results.append({
            "scenario": name,
            "start": start,
            "end": end,
            **result
        })

    return pd.DataFrame(results)