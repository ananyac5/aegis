import numpy as np
import pandas as pd

from scipy.stats import chi2
from scipy.special import xlogy


def kupiec_test(
    breaches: int,
    observations: int,
    confidence: float
) -> dict:
    """Perform the Kupiec unconditional coverage test."""

    if observations <= 0:
        raise ValueError("Observations must be positive.")

    if not 0 <= breaches <= observations:
        raise ValueError("Invalid breach count.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    expected_rate = 1 - confidence
    observed_rate = breaches / observations

    log_null = (
        xlogy(breaches, expected_rate)
        + xlogy(
            observations - breaches,
            1 - expected_rate
        )
    )

    log_alternative = (
        xlogy(breaches, observed_rate)
        + xlogy(
            observations - breaches,
            1 - observed_rate
        )
    )

    statistic = max(
        0.0,
        float(-2 * (log_null - log_alternative))
    )

    p_value = float(chi2.sf(statistic, df=1))

    return {
        "test_statistic": statistic,
        "p_value": p_value,
        "reject_coverage": p_value < 0.05
    }


def evaluate_backtest(
    results: pd.DataFrame
) -> dict:
    """Summarize VaR forecast performance."""

    if results.empty:
        raise ValueError("Backtest results cannot be empty.")

    if results["confidence"].nunique() != 1:
        raise ValueError("Confidence levels must match.")

    if results["model"].nunique() != 1:
        raise ValueError("Risk models must match.")

    observations = len(results)
    breaches = int(results["breach"].sum())
    confidence = float(results["confidence"].iloc[0])

    expected_rate = 1 - confidence
    observed_rate = breaches / observations

    return {
        "observations": observations,
        "actual_breaches": breaches,
        "expected_breaches": observations * expected_rate,
        "observed_breach_rate": observed_rate,
        "expected_breach_rate": expected_rate,
        "coverage_error": abs(
            observed_rate - expected_rate
        ),
        **kupiec_test(
            breaches,
            observations,
            confidence
        )
    }