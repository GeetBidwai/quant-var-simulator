# quant-var-simulator

An interactive web application for modeling multi-asset portfolio tail risk, Value at Risk (VaR), and Conditional Value at Risk (CVaR) across Indian NSE equities using Cholesky-correlated Monte Carlo simulations.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Web_App-Streamlit-FF4B4B)
![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75)

## Overview

Standard portfolio trackers measure historical returns but rarely quantify downside tail exposure across correlated assets. `quant-var-simulator` fetches live adjusted market data for NSE-listed stocks (`*.NS`), estimates empirical drift and covariance structures, and simulates thousands of correlated forward price paths in the browser.

### Key Capabilities
* **Correlated Multi-Asset Monte Carlo (GBM):** Preserves cross-asset correlation using Cholesky decomposition ($L L^T = \Sigma$) with automatic positive semi-definite (PSD) eigenvalue clipping for short lookback windows.
* **Three-Way VaR & Expected Shortfall (CVaR):** Compares Historical, Parametric (Gaussian), and Forward Monte Carlo 95% VaR and CVaR metrics side by side.
* **Risk-Adjusted Performance Metrics:** Computes annualized return, annualized volatility, Sharpe ratio, Sortino ratio (benchmarked against the Indian 10Y G-Sec yield), and historical Maximum Drawdown.
* **Interactive Web Visualizations:** Renders percentile fan charts (5th–95th confidence bands), terminal wealth distributions with VaR/CVaR cutoffs, and log-return correlation heatmaps.

---

## Project Architecture

```text
quant-var-simulator/
├── app.py                  # Interactive Streamlit + Plotly web interface
├── requirements.txt        # Pinned Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Cached NSE price fetcher & log-return cleaner
│   └── risk_engine.py      # Pure NumPy/SciPy Cholesky GBM & VaR/CVaR engine
└── tests/
    └── test_risk_engine.py # Unit tests for weight validation, seeding, & CVaR bounds