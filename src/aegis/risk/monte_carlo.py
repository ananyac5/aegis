import numpy as np
import pandas as pd

from aegis.analytics.portfolio import validate_weights
from aegis.risk.value_at_risk import historical_var
from aegis.risk.expected_shortfall import historical_es


def simulate_portfolio_returns(
    returns: pd.DataFrame,
    weights: pd.Series,
    simulations: int = 100_000,
    seed: int = 42
) -> pd.Series:
    """Simulate correlated daily portfolio returns."""

    if simulations < 2:
        raise ValueError(
            "At least two simulations are required."
        )

    if len(returns) < 2:
        raise ValueError(
            "Insufficient historical observations."
        )

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite.")

    weights = validate_weights(weights, returns)

    mean = returns.mean().to_numpy()
    covariance = returns.cov(ddof=1).to_numpy()

    rng = np.random.default_rng(seed)

    simulated_assets = rng.multivariate_normal(
        mean=mean,
        cov=covariance,
        size=simulations,
        check_valid="raise"
    )

    simulated_portfolio = (
        simulated_assets @ weights.to_numpy()
    )

    return pd.Series(
        simulated_portfolio,
        name="simulated_return"
    )


def monte_carlo_risk(
    returns: pd.DataFrame,
    weights: pd.Series,
    confidence: float = 0.95,
    simulations: int = 100_000,
    seed: int = 42
) -> dict[str, float]:
    """Estimate portfolio VaR and ES through simulation."""

    simulated = simulate_portfolio_returns(
        returns,
        weights,
        simulations,
        seed
    )

    return {
        "var": historical_var(simulated, confidence),
        "expected_shortfall": historical_es(
            simulated, confidence
        ),
        "mean": float(simulated.mean()),
        "volatility": float(simulated.std(ddof=1))
    }