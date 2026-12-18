# Quant VaR Simulator — NSE Portfolio Monte Carlo Engine

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://quant-var-simulator.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-passing-2EA44F?style=flat&logo=pytest&logoColor=white)

An interactive quantitative portfolio risk and tail-loss simulation engine built for **National Stock Exchange (NSE)** equities. Models multi-asset return co-movements via Cholesky decomposition across Gaussian, fat-tailed Student-$t$, and empirical historical bootstrap processes, benchmarked against **NIFTY 50 (`^NSEI`)**.

**Live Dashboard:** [https://quant-var-simulator.streamlit.app/](https://quant-var-simulator.streamlit.app/)

---

## Key Features

- **Multi-Regime Monte Carlo Engine (`1,000` – `20,000` paths):**
  - **Gaussian GBM:** Correlated Geometric Brownian Motion using exact log-return drift and Cholesky-factored covariance.
  - **Fat-Tailed Student-$t$ ($\nu \in [3, 15]$):** Captures excess kurtosis and systemic crash clustering via Chi-square variance-scaled multivariate $t$ shocks.
  - **Empirical Historical Bootstrap:** Non-parametric day resampling that preserves exact historical cross-asset tail dependencies without distributional assumptions.
- **Comprehensive Risk & Performance Suite:**
  - 1-Day **Historical VaR/CVaR**, 1-Day **Parametric VaR**, and Horizon-Scaled **Monte Carlo VaR & Expected Shortfall (CVaR)** at the 95% confidence level.
  - **Sharpe Ratio**, **Sortino Ratio**, **Maximum Drawdown**, and **Portfolio Beta ($\beta$)** relative to `^NSEI` (NIFTY 50).
- **Portfolio Construction & Optimization:**
  - Interactive allocation sliders, **Equal-Weight** reset, and long-only **Minimum Variance Optimizer** (`scipy.optimize.minimize` via SLSQP with per-asset concentration caps).
  - Supports all NSE stocks (`*.NS`), ETFs (`NIFTYBEES.NS`, `GOLDBEES.NS`), and benchmark indices (`^NSEI`, `^NSEBANK`).
- **Exportable Analytics:** Download percentile wealth trajectories (`P05` through `P95`) directly as CSV.

---

## Quantitative Methodology

1. **Log Returns & Covariance Regularization:**
   $$r_{i,t} = \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)$$
   Daily log returns are aligned across overlapping trading sessions. The sample covariance matrix $\Sigma$ is factored via Cholesky decomposition ($\Sigma = LL^\top$), with eigenvalue clipping fallback to guarantee positive semi-definiteness.

2. **Correlated Return Generation:**
   - **Gaussian GBM:** $\mathbf{r}_t = \boldsymbol{\mu} + L\mathbf{z}_t, \quad \mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, I)$
   - **Multivariate Student-$t$:** $\mathbf{r}_t = \boldsymbol{\mu} + \sqrt{\frac{\nu - 2}{\chi^2_\nu}}\, L\mathbf{z}_t$ (scaled so covariance equals $\Sigma$ for $\nu > 2$)
   - Portfolio simple daily return: $R_{p,t} = \sum_{i=1}^N w_i \left(e^{r_{i,t}} - 1\right)$

3. **Tail Risk Metrics ($\alpha = 0.05$):**
   - **Value at Risk ($\text{VaR}_{95\%}$):** $-F_R^{-1}(0.05)$
   - **Conditional VaR / Expected Shortfall ($\text{CVaR}_{95\%}$):** $-\mathbb{E}[R \mid R \le -\text{VaR}_{95\%}]$

---

## Project Architecture

```text
quant-var-simulator/
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Framework-agnostic NSE historical data ingestion via yfinance
│   └── risk_engine.py       # Vectorized NumPy/SciPy risk metrics, optimizer & MC simulators
├── test/
│   └── test_risk_engine.py  # Pytest unit tests for Cholesky, VaR/CVaR, Student-t & SLSQP weights
├── app.py                   # Interactive Streamlit + Plotly web application
├── pyproject.toml           # Pytest configuration
└── requirements.txt         # Runtime dependencies
```

---

## Local Setup & Testing

```bash
git clone [https://github.com/GeetBidwai/quant-var-simulator.git](https://github.com/GeetBidwai/quant-var-simulator.git)
cd quant-var-simulator
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit test suite
python -m pytest -v

# Launch dashboard locally
streamlit run app.py
```

---

## Disclaimer

This software is built for quantitative research, risk education, and portfolio simulation purposes only. Historical performance and Monte Carlo projections do not constitute financial or investment advice.