from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from aegis.database.repository import get_price_matrix
from aegis.analytics.statistics import (
    calculate_return_matrix,
    correlation_matrix
)
from aegis.analytics.portfolio import portfolio_returns
from aegis.risk.value_at_risk import (
    historical_var,
    parametric_var
)
from aegis.risk.expected_shortfall import (
    historical_es,
    parametric_es
)
from aegis.risk.student_t import student_t_risk
from aegis.risk.monte_carlo import monte_carlo_risk
from aegis.anomaly.zscore import detect_return_anomalies


OUTPUT = Path("docs/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.style.use("dark_background")

COLORS = ["#60A5FA", "#34D399", "#FBBF24"]
BACKGROUND = "#0D1117"

prices = get_price_matrix("2020-01-01", "2025-01-01")
returns = calculate_return_matrix(prices)

allocations = {
    "Technology": {
        "AAPL": 0.25,
        "MSFT": 0.25,
        "NVDA": 0.25,
        "GOOGL": 0.25
    },
    "Diversified": {
        "AAPL": 0.20,
        "MSFT": 0.20,
        "JPM": 0.20,
        "GLD": 0.20,
        "TLT": 0.20
    },
    "Market Benchmark": {
        "SPY": 1.0
    }
}

portfolios = {}

for name, allocation in allocations.items():
    weights = pd.Series(allocation)

    portfolios[name] = portfolio_returns(
        returns[weights.index], weights
    )


def save_figure(fig, filename):
    fig.patch.set_facecolor(BACKGROUND)

    for ax in fig.axes:
        ax.set_facecolor(BACKGROUND)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=180,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print(f"Created: {filename}")


# 1. Portfolio performance

fig, ax = plt.subplots(figsize=(12, 6))

for (name, daily), color in zip(
    portfolios.items(), COLORS
):
    cumulative = (1 + daily).cumprod() * 100000

    ax.plot(
        cumulative.index,
        cumulative,
        label=name,
        color=color,
        linewidth=2
    )

ax.set_title("AEGIS | Historical Portfolio Performance")
ax.set_ylabel("Portfolio Value ($)")
ax.set_xlabel("Year")
ax.legend()
ax.grid(alpha=0.15)

save_figure(fig, "portfolio_performance.png")


# 2. Correlation matrix

correlation = correlation_matrix(returns)

fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(correlation.columns)))
ax.set_yticks(range(len(correlation.index)))

ax.set_xticklabels(correlation.columns, rotation=45)
ax.set_yticklabels(correlation.index)

for i in range(len(correlation.index)):
    for j in range(len(correlation.columns)):
        value = correlation.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(value) > 0.6 else "black"
        )

fig.colorbar(image, ax=ax)
ax.set_title("AEGIS | Asset Return Correlation Matrix")

save_figure(fig, "correlation_matrix.png")


# 3. Risk model comparison

risk_records = []

for name, allocation in allocations.items():

    weights = pd.Series(allocation)
    daily = portfolios[name]

    monte = monte_carlo_risk(
        returns[weights.index],
        weights,
        confidence=0.99
    )

    student = student_t_risk(daily, 0.99)

    risk_records.append({
        "Portfolio": name,
        "Historical": historical_es(daily, 0.99),
        "Normal": parametric_es(daily, 0.99),
        "Monte Carlo": monte["expected_shortfall"],
        "Student's t": student["expected_shortfall"]
    })

risk = pd.DataFrame(risk_records).set_index("Portfolio")

fig, ax = plt.subplots(figsize=(12, 6))

(risk * 100).plot(
    kind="bar",
    ax=ax,
    color=["#60A5FA", "#FBBF24", "#A78BFA", "#34D399"],
    rot=0
)

ax.set_title("AEGIS | 99% Expected Shortfall Comparison")
ax.set_ylabel("Expected Shortfall (%)")
ax.set_xlabel("")
ax.grid(axis="y", alpha=0.15)

save_figure(fig, "risk_model_comparison.png")


# 4. Statistical anomalies

result = detect_return_anomalies(returns["NVDA"])

anomalies = result[
    result["is_anomaly"].fillna(False)
]

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    result.index,
    result["z_score"],
    color="#60A5FA",
    linewidth=0.8,
    alpha=0.8,
    label="Rolling Z-score"
)

ax.scatter(
    anomalies.index,
    anomalies["z_score"],
    color="#F87171",
    s=35,
    label="Detected anomaly",
    zorder=5
)

ax.axhline(3, color="#FBBF24", linestyle="--")
ax.axhline(-3, color="#FBBF24", linestyle="--")

ax.set_title("AEGIS | NVIDIA Statistical Anomaly Detection")
ax.set_ylabel("Rolling Z-score")
ax.legend()
ax.grid(alpha=0.15)

save_figure(fig, "anomaly_detection.png")


# 5. Out-of-sample backtesting

backtests = pd.read_csv(
    "data/processed/backtesting_results.csv"
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, confidence in zip(axes, [0.95, 0.99]):

    selected = backtests[
        np.isclose(backtests["confidence"], confidence)
    ]

    table = selected.pivot(
        index="portfolio",
        columns="model",
        values="observed_breach_rate"
    )

    table = table.reindex(list(allocations))

    (table * 100).plot(
        kind="bar",
        ax=ax,
        color=COLORS,
        rot=0
    )

    ax.axhline(
        (1 - confidence) * 100,
        color="#F87171",
        linestyle="--",
        label="Expected breach rate"
    )

    ax.set_title(f"{confidence:.0%} VaR Coverage")
    ax.set_ylabel("Observed Breach Rate (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.15)

fig.suptitle("AEGIS | Out-of-Sample Risk Model Backtesting")

save_figure(fig, "backtesting_comparison.png")

print("\nAll five research figures generated.")