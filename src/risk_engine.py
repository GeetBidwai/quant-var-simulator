from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

TRADING_DAYS = 252
SimMethod = Literal["gbm", "student_t", "bootstrap"]


@dataclass(frozen=True)
class RiskReport:
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    beta: float | None
    hist_var_95: float
    hist_cvar_95: float
    param_var_95: float
    mc_var_95: float
    mc_cvar_95: float
    median_terminal_value: float
    p05_terminal_value: float
    p95_terminal_value: float
    simulated_paths: np.ndarray


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute clean daily log returns from an adjusted close price DataFrame."""
    clean_prices = prices.sort_index().ffill().dropna()
    return np.log(clean_prices / clean_prices.shift(1)).dropna()


def _nearest_psd_cholesky(cov: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Compute Cholesky factor L such that L @ L.T ≈ cov, clipping tiny negative eigenvalues."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_clipped = np.clip(eigvals, eps, None)
        cov_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        return np.linalg.cholesky(cov_psd)


def optimize_min_variance_weights(prices: pd.DataFrame, max_weight: float = 0.40) -> np.ndarray:
    """Compute long-only Minimum Variance portfolio weights with a per-asset cap."""
    log_rets = compute_log_returns(prices)
    cov = log_rets.cov().to_numpy() * TRADING_DAYS
    n_assets = cov.shape[0]
    effective_cap = max(max_weight, 1.0 / n_assets + 1e-4)

    init_w = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, min(1.0, effective_cap)) for _ in range(n_assets)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not res.success:
        return init_w
    weights = np.clip(res.x, 0.0, 1.0)
    return weights / weights.sum()


def simulate_portfolio_paths(
    log_returns: pd.DataFrame,
    weights: np.ndarray,
    initial_capital: float = 100_000.0,
    horizon_days: int = 252,
    n_sims: int = 10_000,
    method: SimMethod = "gbm",
    df_t: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate correlated multi-asset portfolio value paths via:
      - 'gbm': Multivariate Gaussian Geometric Brownian Motion (Cholesky)
      - 'student_t': Multivariate Student-t fat-tailed shocks (Cholesky + Chi-square scaling)
      - 'bootstrap': Empirical historical block/day resampling preserving exact cross-asset tail co-movements
    """
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0, atol=1e-4):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {weights.sum():.6f}")
    if log_returns.shape[1] != len(weights):
        raise ValueError("Number of assets in log_returns must match length of weights.")

    rng = np.random.default_rng(seed)
    n_assets = len(weights)

    if method == "bootstrap":
        hist_matrix = log_returns.to_numpy()
        idx = rng.integers(0, len(hist_matrix), size=(n_sims, horizon_days))
        correlated_log_rets = hist_matrix[idx]
    else:
        mu = log_returns.mean().to_numpy()
        cov = log_returns.cov().to_numpy()
        chol = _nearest_psd_cholesky(cov)
        z = rng.standard_normal(size=(n_sims, horizon_days, n_assets))

        if method == "student_t":
            if df_t <= 2.0:
                raise ValueError("Student-t degrees of freedom must exceed 2.0 for finite variance.")
            chi2_draws = rng.chisquare(df=df_t, size=(n_sims, horizon_days, 1))
            # Scale multivariate t so its covariance matches empirical sample covariance
            scale = np.sqrt((df_t - 2.0) / chi2_draws)
            shocks = z * scale
        elif method == "gbm":
            shocks = z
        else:
            raise ValueError(f"Unsupported simulation method: {method}")

        correlated_log_rets = mu + shocks @ chol.T

    asset_simple_rets = np.expm1(correlated_log_rets)
    port_daily_rets = asset_simple_rets @ weights

    growth_factors = np.cumprod(1.0 + port_daily_rets, axis=1)
    paths = np.empty((n_sims, horizon_days + 1), dtype=float)
    paths[:, 0] = initial_capital
    paths[:, 1:] = initial_capital * growth_factors
    return paths


# Backward-compatible alias for existing tests
simulate_gbm_paths = simulate_portfolio_paths


def run_portfolio_risk_analysis(
    prices: pd.DataFrame,
    weights: list[float] | np.ndarray,
    initial_capital: float = 100_000.0,
    horizon_days: int = 252,
    n_sims: int = 10_000,
    risk_free_rate: float = 0.072,
    alpha: float = 0.05,
    method: SimMethod = "gbm",
    df_t: float = 5.0,
    benchmark_prices: pd.Series | None = None,
    seed: int = 42,
) -> RiskReport:
    """Compute historical risk metrics, benchmark beta, and forward VaR/CVaR."""
    weights_arr = np.asarray(weights, dtype=float)
    log_rets = compute_log_returns(prices)

    simple_rets = np.expm1(log_rets)
    port_hist_rets = simple_rets.to_numpy() @ weights_arr
    port_series = pd.Series(port_hist_rets, index=simple_rets.index)

    ann_return = float(np.mean(port_hist_rets) * TRADING_DAYS)
    ann_vol = float(np.std(port_hist_rets, ddof=1) * np.sqrt(TRADING_DAYS))

    daily_rf = risk_free_rate / TRADING_DAYS
    excess_rets = port_hist_rets - daily_rf
    sharpe = float((np.mean(excess_rets) / np.std(excess_rets, ddof=1)) * np.sqrt(TRADING_DAYS))

    downside_diffs = np.minimum(port_hist_rets - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diffs**2)) * np.sqrt(TRADING_DAYS))
    sortino = float((ann_return - risk_free_rate) / downside_dev) if downside_dev > 0 else np.nan

    cum_wealth = np.cumprod(1.0 + port_hist_rets)
    running_peak = np.maximum.accumulate(cum_wealth)
    max_dd = float(np.min((cum_wealth - running_peak) / running_peak))

    # Optional Portfolio Beta vs. Benchmark (e.g., NIFTY 50)
    beta_val: float | None = None
    if benchmark_prices is not None:
        bench_rets = benchmark_prices.sort_index().pct_change().dropna()
        aligned = pd.concat([port_series, bench_rets], axis=1, join="inner").dropna()
        if len(aligned) >= 30 and aligned.iloc[:, 1].var() > 0:
            cov_pb = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1], ddof=1)[0, 1]
            beta_val = float(cov_pb / aligned.iloc[:, 1].var(ddof=1))

    var_cutoff = np.quantile(port_hist_rets, alpha)
    hist_var_95 = float(-var_cutoff)
    hist_cvar_95 = float(-port_hist_rets[port_hist_rets <= var_cutoff].mean())

    mu_d = float(np.mean(port_hist_rets))
    sigma_d = float(np.std(port_hist_rets, ddof=1))
    param_var_95 = float(-(mu_d + norm.ppf(alpha) * sigma_d))

    paths = simulate_portfolio_paths(
        log_returns=log_rets,
        weights=weights_arr,
        initial_capital=initial_capital,
        horizon_days=horizon_days,
        n_sims=n_sims,
        method=method,
        df_t=df_t,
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
        beta=beta_val,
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