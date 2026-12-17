from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


@dataclass(frozen=True)
class RiskReport:
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    hist_var_95: float
    hist_cvar_95: float
    param_var_95: float
    mc_var_95: float
    mc_cvar_95: float
    median_terminal_value: float
    p05_terminal_value: float
    p95_terminal_value: float
    simulated_paths: np.ndarray  # shape: (n_sims, horizon_days + 1)


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute clean daily log returns from an adjusted close price DataFrame."""
    clean_prices = prices.sort_index().ffill().dropna()
    log_rets = np.log(clean_prices / clean_prices.shift(1)).dropna()
    return log_rets


def _nearest_psd_cholesky(cov: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Compute Cholesky factor L such that L @ L.T ≈ cov, clipping tiny negative eigenvalues."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_clipped = np.clip(eigvals, eps, None)
        cov_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        return np.linalg.cholesky(cov_psd)


def simulate_gbm_paths(
    log_returns: pd.DataFrame,
    weights: np.ndarray,
    initial_capital: float = 100_000.0,
    horizon_days: int = 252,
    n_sims: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate correlated multi-asset GBM portfolio value paths using Cholesky decomposition.

    Returns:
        np.ndarray of shape (n_sims, horizon_days + 1) representing INR portfolio values.
    """
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-4):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {weights.sum():.6f}")
    if log_returns.shape[1] != len(weights):
        raise ValueError("Number of assets in log_returns must match length of weights.")

    mu = log_returns.mean().to_numpy()          # daily mean log return vector (N,)
    cov = log_returns.cov().to_numpy()          # daily covariance matrix (N, N)
    chol = _nearest_psd_cholesky(cov)           # lower triangular (N, N)

    # Under log-return inputs, sample mean already equals (mu_arith - 0.5 * sigma^2)
    drift = mu                                  # (N,)

    rng = np.random.default_rng(seed)
    # Standard normal draws: (n_sims, horizon_days, n_assets)
    z = rng.standard_normal(size=(n_sims, horizon_days, len(weights)))
    # Correlated daily asset log returns: (n_sims, horizon_days, n_assets)
    correlated_log_rets = drift + z @ chol.T

    # Convert daily log returns to simple returns per asset, then weight at portfolio level
    asset_simple_rets = np.expm1(correlated_log_rets)
    port_daily_rets = asset_simple_rets @ weights  # (n_sims, horizon_days)

    # Compound portfolio value over time
    growth_factors = np.cumprod(1.0 + port_daily_rets, axis=1)
    paths = np.empty((n_sims, horizon_days + 1), dtype=float)
    paths[:, 0] = initial_capital
    paths[:, 1:] = initial_capital * growth_factors
    return paths


def run_portfolio_risk_analysis(
    prices: pd.DataFrame,
    weights: list[float] | np.ndarray,
    initial_capital: float = 100_000.0,
    horizon_days: int = 252,
    n_sims: int = 10_000,
    risk_free_rate: float = 0.0675,
    alpha: float = 0.05,
    seed: int = 42,
) -> RiskReport:
    """
    Compute historical risk metrics and Monte Carlo horizon VaR/CVaR for an NSE portfolio.
    """
    weights_arr = np.asarray(weights, dtype=float)
    log_rets = compute_log_returns(prices)

    # Historical daily simple portfolio returns
    simple_rets = np.expm1(log_rets)
    port_hist_rets = simple_rets.to_numpy() @ weights_arr

    ann_return = float(np.mean(port_hist_rets) * TRADING_DAYS)
    ann_vol = float(np.std(port_hist_rets, ddof=1) * np.sqrt(TRADING_DAYS))

    # Sharpe & Sortino (downside deviation relative to daily risk-free target)
    daily_rf = risk_free_rate / TRADING_DAYS
    excess_rets = port_hist_rets - daily_rf
    sharpe = float((np.mean(excess_rets) / np.std(excess_rets, ddof=1)) * np.sqrt(TRADING_DAYS))

    downside_diffs = np.minimum(port_hist_rets - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diffs**2)) * np.sqrt(TRADING_DAYS))
    sortino = float((ann_return - risk_free_rate) / downside_dev) if downside_dev > 0 else np.nan

    # Historical Max Drawdown
    cum_wealth = np.cumprod(1.0 + port_hist_rets)
    running_peak = np.maximum.accumulate(cum_wealth)
    drawdowns = (cum_wealth - running_peak) / running_peak
    max_dd = float(np.min(drawdowns))

    # 1-Day Historical & Parametric VaR / CVaR (expressed as positive loss fractions)
    var_cutoff = np.quantile(port_hist_rets, alpha)
    hist_var_95 = float(-var_cutoff)
    hist_cvar_95 = float(-port_hist_rets[port_hist_rets <= var_cutoff].mean())

    mu_d = float(np.mean(port_hist_rets))
    sigma_d = float(np.std(port_hist_rets, ddof=1))
    param_var_95 = float(-(mu_d + norm.ppf(alpha) * sigma_d))

    # Horizon Monte Carlo VaR / CVaR
    paths = simulate_gbm_paths(
        log_returns=log_rets,
        weights=weights_arr,
        initial_capital=initial_capital,
        horizon_days=horizon_days,
        n_sims=n_sims,
        seed=seed,
    )
    terminal_values = paths[:, -1]
    horizon_returns = (terminal_values - initial_capital) / initial_capital

    mc_cutoff = np.quantile(horizon_returns, alpha)
    mc_var_95 = float(-mc_cutoff)
    mc_cvar_95 = float(-horizon_returns[horizon_returns <= mc_cutoff].mean())

    return RiskReport(
        annual_return=ann_return,
        annual_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        hist_var_95=hist_var_95,
        hist_cvar_95=hist_cvar_95,
        param_var_95=param_var_95,
        mc_var_95=mc_var_95,
        mc_cvar_95=mc_cvar_95,
        median_terminal_value=float(np.median(terminal_values)),
        p05_terminal_value=float(np.quantile(terminal_values, 0.05)),
        p95_terminal_value=float(np.quantile(terminal_values, 0.95)),
        simulated_paths=paths,
    )