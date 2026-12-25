 
<div align="center">

# A E G I S

### Market & Risk Analytics Engine

*Quantitative Finance · Statistical Modeling · Backend Engineering*

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[![CI](https://github.com/ananyac5/aegis/actions/workflows/ci.yml/badge.svg)](https://github.com/ananyac5/aegis/actions)
![Tests](https://img.shields.io/badge/Tests-98%20Passing-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

**[Research Report](docs/RESEARCH.md) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-reference)**

</div>

---

## Overview

AEGIS is a quantitative financial analytics engine
that integrates statistical modeling, numerical
optimization, financial mathematics, and backend
software engineering.

The platform processes historical financial market
data, constructs portfolios, estimates financial
risk, detects statistical anomalies, evaluates
historical stress scenarios, and validates risk
forecasts through rolling out-of-sample backtesting.

Rather than relying on black-box predictions, AEGIS
emphasizes interpretable mathematical models,
reproducible experiments, and statistical validation.

## Project at a Glance

| Metric | Result |
|---|---:|
| Historical market observations | 12,580 |
| Financial assets | 10 |
| Historical research period | 2020–2024 |
| Risk estimation methods | 4 |
| Monte Carlo scenarios per comparison | 300,000 |
| Evaluated asset-day observations | 11,970 |
| Statistical anomalies detected | 154 |
| Backtesting configurations | 18 |
| Out-of-sample forecasts | 18,090 |
| REST API endpoints | 10 |
| Automated tests | 98 |

## Research Highlights

### Portfolio Analytics

![Portfolio Performance](docs/figures/portfolio_performance.png)

The diversified portfolio exhibited approximately
49.75% lower annualized volatility than the
technology-focused portfolio over the research period.

| Portfolio | Annualized Volatility | Cumulative Return |
|---|---:|---:|
| Technology | 32.16% | 448.58% |
| Diversified | 16.16% | 108.61% |
| Market Benchmark | 21.00% | 94.59% |

These results assume hypothetical constant-weight,
daily-rebalanced portfolios without transaction costs.

### Asset Correlation

![Correlation Matrix](docs/figures/correlation_matrix.png)

Portfolio covariance and correlation analysis
quantifies inter-asset relationships and
diversification effects.

### Quantitative Risk Modeling

![Risk Models](docs/figures/risk_model_comparison.png)

AEGIS implements four approaches to estimating
Value at Risk and Expected Shortfall:

| Model | Methodology |
|---|---|
| Historical | Empirical return distribution |
| Parametric | Gaussian probability model |
| Monte Carlo | Multivariate normal simulation |
| Student's t | Heavy-tailed probability distribution |

Monte Carlo VaR estimates differed from their
analytical Gaussian counterparts by approximately
0.18%–0.75% in relative terms.

Student's t-distribution parameters are estimated
using constrained maximum likelihood and
numerical optimization with fallback methods.

### Statistical Anomaly Detection

![Anomaly Detection](docs/figures/anomaly_detection.png)

A rolling Z-score detector identified 154 anomalies
across 11,970 evaluated asset-day observations.

- Rolling estimation window: 60 trading days
- Absolute Z-score threshold: 3
- Overall anomaly rate: 1.29%
- Maximum absolute Z-score: 11.178

The detector uses preceding observations to avoid
look-ahead bias.

### Historical Stress Testing

AEGIS evaluates portfolio behavior during selected
periods of historical financial instability.

| Scenario | SPY Cumulative Return |
|---|---:|
| COVID-19 Market Crash | -33.40% |
| 2022 Market Selloff | -24.06% |
| August 2024 Market Turbulence | -4.54% |

### Out-of-Sample Backtesting

![Backtesting Comparison](docs/figures/backtesting_comparison.png)

The research evaluates 18 model configurations
using 252-day rolling estimation windows.

| Confidence Level | Configurations | Coverage Not Rejected |
|---|---:|---:|
| 95% | 9 | 9 |
| 99% | 9 | 0 |

The Kupiec unconditional coverage test indicates
that all evaluated models underestimated extreme
loss frequency at 99% confidence.

Heavy-tailed modeling reduced 99% breach
frequencies relative to Gaussian modeling,
but did not eliminate tail-risk underestimation.

See the complete [research report](docs/RESEARCH.md)
for methodology, experimental results, and limitations.

## Architecture

```mermaid
flowchart TD
    A[Yahoo Finance] --> B[Market Data Ingestion]
    B --> C[Data Validation]
    C --> D[(PostgreSQL)]

    D --> E[Quantitative Analytics Engine]

    E --> F[Portfolio Analytics]
    E --> G[Risk Modeling]
    E --> H[Anomaly Detection]
    E --> I[Stress Testing]
    E --> J[Backtesting]

    G --> K[Historical and Gaussian]
    G --> L[Monte Carlo]
    G --> M[Student's t]

    F --> N[FastAPI]
    G --> N
    H --> N
    I --> N
    J --> N

    N --> O[Swagger REST API]

    P[Pytest] -.-> E
    P -.-> N
    Q[GitHub Actions] --> P
    R[Docker Compose] -.-> D
    R -.-> N
```

## Mathematical Foundations

AEGIS applies concepts from:

- Probability theory and statistical inference
- Linear algebra and portfolio covariance
- Simple and logarithmic returns
- Annualized volatility estimation
- Empirical quantile estimation
- Value at Risk and Expected Shortfall
- Multivariate probability distributions
- Monte Carlo simulation
- Maximum likelihood estimation
- Constrained numerical optimization
- Rolling-window statistical estimation
- Z-score anomaly detection
- Likelihood-ratio hypothesis testing
- Financial time-series backtesting

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Numerical Computing | NumPy, SciPy |
| Data Analysis | Pandas |
| Market Data | yfinance |
| Database | PostgreSQL |
| Database Access | SQLAlchemy, Psycopg |
| Backend | FastAPI, Pydantic, Uvicorn |
| Visualization | Matplotlib |
| Testing | Pytest, HTTPX |
| Containerization | Docker, Docker Compose |
| Continuous Integration | GitHub Actions |

## Repository Structure

```text
aegis/
├── src/
│   └── aegis/
│       ├── ingestion/
│       ├── database/
│       ├── analytics/
│       ├── risk/
│       ├── anomaly/
│       ├── stress/
│       ├── backtesting/
│       └── api/
├── tests/
├── scripts/
│   └── generate_figures.py
├── sql/
│   └── schema.sql
├── docs/
│   ├── figures/
│   └── RESEARCH.md
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

## Quick Start

### Requirements

- Git
- Docker
- Docker Compose

### 1. Clone the repository

```bash
git clone https://github.com/ananyac5/aegis.git
cd aegis
```

### 2. Configure environment variables

Generate a local database password:

```bash
printf 'POSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env.docker
```

### 3. Start the application

```bash
docker compose --env-file .env.docker up -d --build
```

### 4. Populate the database

```bash
docker compose --env-file .env.docker exec -T api python - <<'PY'
from aegis.ingestion.market_data import (
    DEFAULT_TICKERS,
    fetch_multiple_assets
)
from aegis.database.loader import load_market_data

data = fetch_multiple_assets(
    DEFAULT_TICKERS,
    "2020-01-01",
    "2025-01-01"
)

print(f"Records loaded: {load_market_data(data):,}")
PY
```

Market data retrieval requires an internet connection.
Downloaded observations may differ from the original
research snapshot due to provider revisions.

### 5. Access the API

- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Available assets: http://localhost:8000/assets

### 6. Run automated tests

```bash
docker compose --env-file .env.docker exec api python -m pytest tests/ -q
```

The full integration suite expects the original
historical dataset structure and reference counts.

### Stop the application

```bash
docker compose --env-file .env.docker down
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application metadata |
| GET | `/health` | Database connectivity |
| GET | `/assets` | Available market assets |
| GET | `/market/{ticker}` | Historical market prices |
| GET | `/analytics/{ticker}` | Asset return statistics |
| POST | `/portfolio` | Portfolio performance |
| POST | `/risk` | VaR and Expected Shortfall |
| GET | `/anomalies/{ticker}` | Statistical anomalies |
| POST | `/stress` | Historical stress testing |
| POST | `/backtest` | Rolling risk forecast evaluation |

### Example Risk Request

```bash
curl -X POST http://localhost:8000/risk \
  -H "Content-Type: application/json" \
  -d '{
    "weights": {
      "AAPL": 0.25,
      "MSFT": 0.25,
      "NVDA": 0.25,
      "GOOGL": 0.25
    },
    "confidence": 0.99,
    "portfolio_value": 100000,
    "simulations": 100000,
    "seed": 42
  }'
```

## Engineering Validation

AEGIS includes 98 automated tests covering:

- Market data validation
- Return and volatility calculations
- Portfolio mathematics
- Risk estimation
- Monte Carlo reproducibility
- Distribution parameter recovery
- Anomaly detection
- Maximum drawdown
- Look-ahead bias prevention
- Backtesting and hypothesis testing
- REST API integration

All 98 tests have passed locally and in Docker
using the research dataset.

GitHub Actions independently runs 84 database-independent
tests and verifies the Docker image build.

## Research Limitations

AEGIS is an educational quantitative research
prototype, not a production trading platform.

- Historical performance is not predictive of future returns.
- Portfolio selection may introduce selection bias.
- Transaction costs and liquidity constraints are omitted.
- Symmetric distributions may fail to capture asymmetric risk.
- Volatility clustering is not explicitly modeled.
- No untouched final holdout dataset was used.
- Extreme-tail risk estimates remain imperfect.
- The API is configured for local research use.

## Author

**Sai Ananya Chintalapati**

Statistics and Data Science | The University of Texas at Austin

[GitHub](https://github.com/ananyac5)

---

<div align="center">

**AEGIS — Quantifying Risk. Understanding Uncertainty.**

Built for statistical research, quantitative
financial analysis, and reproducible experimentation.

*For educational and research purposes.*

</div>
