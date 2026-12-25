import numpy as np
import pandas as pd
import pytest

from aegis.risk.monte_carlo import (
    simulate_portfolio_returns,
    monte_carlo_risk
)

from aegis.risk.student_t import (
    fit_student_t,
    student_t_risk
)

from aegis.risk.value_at_risk import parametric_var
from aegis.analytics.portfolio import portfolio_returns


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "A": rng.normal(0.001, 0.02, 1000),
        "B": rng.normal(0.0005, 0.01, 1000)
    })


@pytest.fixture
def sample_weights():
    return pd.Series({"A": 0.6, "B": 0.4})


@pytest.fixture
def heavy_tailed_returns():
    rng = np.random.default_rng(42)

    return pd.Series(
        rng.standard_t(df=5, size=5000) * 0.01
    )


def test_simulation_count(sample_returns, sample_weights):
    result = simulate_portfolio_returns(
        sample_returns,
        sample_weights,
        simulations=1000
    )

    assert len(result) == 1000


def test_simulation_reproducibility(
    sample_returns, sample_weights
):
    first = simulate_portfolio_returns(
        sample_returns, sample_weights,
        simulations=1000, seed=42
    )

    second = simulate_portfolio_returns(
        sample_returns, sample_weights,
        simulations=1000, seed=42
    )

    np.testing.assert_array_equal(first, second)


def test_simulation_mean(sample_returns, sample_weights):
    actual = portfolio_returns(
        sample_returns, sample_weights
    )

    simulated = simulate_portfolio_returns(
        sample_returns, sample_weights,
        simulations=100_000
    )

    assert simulated.mean() == pytest.approx(
        actual.mean(), abs=0.0003
    )


def test_simulation_volatility(
    sample_returns, sample_weights
):
    actual = portfolio_returns(
        sample_returns, sample_weights
    )

    simulated = simulate_portfolio_returns(
        sample_returns, sample_weights,
        simulations=100_000
    )

    assert simulated.std() == pytest.approx(
        actual.std(), rel=0.02
    )


def test_monte_carlo_var(
    sample_returns, sample_weights
):
    actual = portfolio_returns(
        sample_returns, sample_weights
    )

    result = monte_carlo_risk(
        sample_returns,
        sample_weights,
        confidence=0.99
    )

    expected = parametric_var(actual, 0.99)

    assert result["var"] == pytest.approx(
        expected, rel=0.03
    )


def test_invalid_simulation_count(
    sample_returns, sample_weights
):
    with pytest.raises(ValueError, match="simulations"):
        simulate_portfolio_returns(
            sample_returns,
            sample_weights,
            simulations=1
        )


def test_student_t_parameters(heavy_tailed_returns):
    result = fit_student_t(heavy_tailed_returns)

    assert result["degrees_of_freedom"] > 2
    assert result["scale"] > 0


def test_student_t_parameter_recovery(
    heavy_tailed_returns
):
    result = fit_student_t(heavy_tailed_returns)

    assert result["degrees_of_freedom"] == pytest.approx(
        5.0, rel=0.35
    )


def test_student_t_es(heavy_tailed_returns):
    result = student_t_risk(
        heavy_tailed_returns, 0.99
    )

    assert result["expected_shortfall"] >= result["var"]


def test_student_t_confidence(heavy_tailed_returns):
    low = student_t_risk(
        heavy_tailed_returns, 0.95
    )

    high = student_t_risk(
        heavy_tailed_returns, 0.99
    )

    assert high["var"] > low["var"]

    assert (
        high["expected_shortfall"]
        > low["expected_shortfall"]
    )


def test_constant_returns():
    returns = pd.Series([0.01, 0.01, 0.01])

    with pytest.raises(ValueError, match="volatility"):
        fit_student_t(returns)