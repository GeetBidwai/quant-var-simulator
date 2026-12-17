import numpy as np
import pandas as pd
import pytest

from src.risk_engine import compute_log_returns, run_portfolio_risk_analysis, simulate_gbm_paths


def _make_synthetic_prices(n_days: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rets = rng.normal(loc=0.0005, scale=0.015, size=(n_days, 3))
    prices = 1000.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=["A.NS", "B.NS", "C.NS"])


def test_weights_must_sum_to_one():
    prices = _make_synthetic_prices()
    log_rets = compute_log_returns(prices)
    with pytest.raises(ValueError, match="sum to 1.0"):
        simulate_gbm_paths(log_rets, weights=np.array([0.5, 0.5, 0.5]))


def test_deterministic_seed_reproducibility():
    prices = _make_synthetic_prices()
    log_rets = compute_log_returns(prices)
    weights = np.array([0.4, 0.35, 0.25])

    paths_1 = simulate_gbm_paths(log_rets, weights, n_sims=500, horizon_days=30, seed=123)
    paths_2 = simulate_gbm_paths(log_rets, weights, n_sims=500, horizon_days=30, seed=123)
    np.testing.assert_allclose(paths_1, paths_2)


def test_cvar_exceeds_or_equals_var():
    prices = _make_synthetic_prices()
    report = run_portfolio_risk_analysis(
        prices=prices,
        weights=[0.4, 0.3, 0.3],
        initial_capital=100_000.0,
        horizon_days=63,
        n_sims=2_000,
    )
    assert report.hist_cvar_95 >= report.hist_var_95
    assert report.mc_cvar_95 >= report.mc_var_95
    assert report.p05_terminal_value <= report.median_terminal_value <= report.p95_terminal_value