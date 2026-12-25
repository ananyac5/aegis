# AEGIS — Quantitative Market Risk Research

## Abstract

AEGIS is a quantitative market and risk analytics
engine designed to evaluate portfolio performance,
financial risk, statistical anomalies, and risk
forecast reliability.

The study analyzes 12,580 historical market price
observations across 10 financial assets from
January 2020 through December 2024.

## 1. Research Objectives

- Evaluate portfolio diversification.
- Compare four quantitative risk estimation methods.
- Investigate heavy-tailed financial return distributions.
- Detect unusual market behavior.
- Evaluate historical financial stress scenarios.
- Validate risk forecasts through rolling backtesting.

## 2. Dataset

- Source: Yahoo Finance
- Period: 2020–2024
- Assets: 10
- Market price observations: 12,580
- Daily return observations per asset: 1,257
- Storage: PostgreSQL

Assets: AAPL, MSFT, NVDA, GOOGL, JPM, V,
CRWD, SPY, GLD, and TLT.

## 3. Portfolio Construction

Three hypothetical portfolios were evaluated using
constant daily-rebalanced weights without
transaction costs.

| Portfolio | Allocation |
|---|---|
| Technology | AAPL, MSFT, NVDA, GOOGL |
| Diversified | AAPL, MSFT, JPM, GLD, TLT |
| Market Benchmark | SPY |

## 4. Portfolio Performance

| Portfolio | Annualized Volatility | Cumulative Return |
|---|---:|---:|
| Technology | 32.16% | 448.58% |
| Diversified | 16.16% | 108.61% |
| Market Benchmark | 21.00% | 94.59% |

The diversified portfolio exhibited approximately
49.75% lower annualized volatility than the
technology portfolio.

![Portfolio Performance](figures/portfolio_performance.png)

![Correlation Matrix](figures/correlation_matrix.png)

## 5. Quantitative Risk Modeling

Four risk estimation approaches were implemented:

1. Historical simulation
2. Parametric normal distribution
3. Multivariate normal Monte Carlo simulation
4. Student's t-distribution

Risk metrics include Value at Risk (VaR)
and Expected Shortfall (ES).

### Monte Carlo Simulation

100,000 simulated daily return scenarios were
generated per portfolio, producing 300,000
scenarios per comparison experiment.

Monte Carlo VaR estimates differed from analytical
normal VaR estimates by approximately 0.18%–0.75%
in relative terms.

### Heavy-Tailed Distribution Modeling

| Portfolio | Sample Excess Kurtosis |
|---|---:|
| Technology | 4.8575 |
| Diversified | 9.6272 |
| Market Benchmark | 11.5082 |

All three portfolios exhibited positive sample
excess kurtosis.

Student's t models were estimated using constrained
maximum likelihood, with alternative numerical
optimization methods available when the primary
optimizer failed.

![Risk Model Comparison](figures/risk_model_comparison.png)

## 6. Statistical Anomaly Detection

A rolling Z-score detector was implemented using
a trailing 60-trading-day window and an absolute
Z-score threshold of 3.

- Evaluated asset-day observations: 11,970
- Detected anomalies: 154
- Overall anomaly rate: 1.29%
- Maximum absolute Z-score: 11.178

The most extreme standardized anomaly occurred
in NVIDIA on May 25, 2023.

![Anomaly Detection](figures/anomaly_detection.png)

These anomalies represent statistical deviations,
not confirmed fraud or cybersecurity incidents.

## 7. Historical Stress Testing

Three historical stress scenarios were evaluated.

### SPY Benchmark Results

| Scenario | Cumulative Return | Maximum Drawdown |
|---|---:|---:|
| COVID-19 Market Crash | -33.40% | 33.72% |
| 2022 Market Selloff | -24.06% | 24.50% |
| August 2024 Market Turbulence | -4.54% | 6.07% |

## 8. Out-of-Sample Backtesting

Risk forecasts were evaluated using:

- 252-trading-day rolling estimation windows
- Three portfolios
- Three risk forecasting models
- Two confidence levels
- 18 model configurations
- 1,005 forecasts per configuration
- 18,090 total forecasts

### 95% VaR Breach Rates

| Portfolio | Historical | Normal | Student's t |
|---|---:|---:|---:|
| Technology | 5.27% | 5.67% | 6.07% |
| Diversified | 5.07% | 5.07% | 5.77% |
| Market Benchmark | 4.48% | 4.98% | 5.37% |

### 99% VaR Breach Rates

| Portfolio | Historical | Normal | Student's t |
|---|---:|---:|---:|
| Technology | 1.89% | 2.39% | 1.89% |
| Diversified | 1.89% | 2.29% | 1.89% |
| Market Benchmark | 1.79% | 2.59% | 2.09% |

### Kupiec Unconditional Coverage Test

At a 5% significance level:

- 95% VaR: coverage was not rejected in all nine
  configurations.
- 99% VaR: coverage was rejected in all nine
  configurations.

Student's t reduced extreme-loss breach frequencies
relative to the normal model at 99% confidence,
but did not eliminate underestimation of tail risk.

![Backtesting Comparison](figures/backtesting_comparison.png)

## 9. Engineering Validation

- 98 automated tests
- 10 REST API endpoints
- PostgreSQL database integration
- Docker and Docker Compose
- GitHub Actions continuous integration
- Reproducible seeded Monte Carlo experiments

## 10. Research Limitations

- Historical results do not guarantee future performance.
- Asset selection may introduce selection bias.
- Transaction costs and liquidity constraints are omitted.
- Portfolio weights are assumed to remain constant.
- Normal and Student's t models assume symmetric returns.
- Rolling models do not explicitly model volatility clustering.
- Extreme-tail estimates are sensitive to limited observations.
- The Kupiec test evaluates unconditional coverage,
  not the independence of forecast breaches.
- The same historical period informed model development
  and evaluation; no untouched final holdout was used.

## 11. Conclusion

AEGIS demonstrates the integration of statistical
inference, numerical optimization, financial mathematics,
data engineering, and backend software development.

The findings illustrate the benefits of diversification
and the limitations of conventional probability models
when estimating extreme financial losses.

Although heavy-tailed modeling improved some tail-risk
estimates, the backtesting results demonstrate that
better distributional fit does not guarantee reliable
out-of-sample risk coverage.

This project is intended for educational and
quantitative research purposes, not investment advice.