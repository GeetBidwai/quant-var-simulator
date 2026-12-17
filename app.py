from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import DEFAULT_NSE_TICKERS, fetch_nse_prices
from src.risk_engine import compute_log_returns, run_portfolio_risk_analysis

st.set_page_config(
    page_title="Quant VaR Simulator | NSE Portfolio Risk",
    page_icon="📉",
    layout="wide",
)

st.title("Quant VaR Simulator — NSE Portfolio Monte Carlo Engine")
st.caption(
    "Cholesky-correlated Geometric Brownian Motion (GBM), Historical/Parametric/MC VaR & CVaR, "
    "and downside risk analytics for Indian equities."
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Portfolio Configuration")

    selected_tickers = st.multiselect(
        "Select NSE Stocks (*.NS)",
        options=DEFAULT_NSE_TICKERS,
        default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "SUNPHARMA.NS"],
    )

    custom_ticker = st.text_input("Add custom NSE ticker (optional)", placeholder="e.g. BAJFINANCE.NS")
    if custom_ticker.strip():
        formatted = custom_ticker.strip().upper()
        if not formatted.endswith(".NS") and not formatted.endswith(".BO"):
            formatted += ".NS"
        if formatted not in selected_tickers:
            selected_tickers.append(formatted)

    st.subheader("Asset Weights")
    raw_weights = []
    for ticker in selected_tickers:
        w = st.slider(f"{ticker}", min_value=0.0, max_value=1.0, value=1.0 / max(len(selected_tickers), 1), step=0.01)
        raw_weights.append(w)

    total_w = sum(raw_weights)
    if total_w > 0:
        weights = np.array(raw_weights) / total_w
        st.info(f"Normalized weights sum to **100%** (raw sum: {total_w:.2f})")
    else:
        weights = np.array([])

    st.divider()
    st.header("Simulation Parameters")
    initial_capital = st.number_input("Initial Capital (INR)", min_value=10_000, max_value=100_000_000, value=500_000, step=50_000)
    lookback_period = st.selectbox("Historical Lookback", options=["1y", "2y", "3y", "5y"], index=2)
    horizon_days = st.selectbox("Forecast Horizon (Trading Days)", options=[21, 63, 126, 252], index=3)
    n_sims = st.select_slider("Monte Carlo Paths", options=[1_000, 2_500, 5_000, 10_000, 20_000], value=10_000)
    risk_free_rate = st.number_input("Risk-Free Rate (India 10Y G-Sec %)", min_value=0.0, max_value=15.0, value=6.75, step=0.25) / 100.0
    seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42)

# --- Validation & Execution ---
if len(selected_tickers) < 2 or total_w <= 0:
    st.warning("Select at least 2 NSE tickers and assign positive weights in the sidebar.")
    st.stop()

try:
    with st.spinner("Fetching NSE market data & running correlated simulations..."):
        prices = fetch_nse_prices(selected_tickers, period=lookback_period)
        report = run_portfolio_risk_analysis(
            prices=prices,
            weights=weights,
            initial_capital=float(initial_capital),
            horizon_days=int(horizon_days),
            n_sims=int(n_sims),
            risk_free_rate=float(risk_free_rate),
            seed=int(seed),
        )
except Exception as exc:
    st.error(f"Simulation Error: {exc}")
    st.stop()

# --- Top KPI Strip ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Annualized Return", f"{report.annual_return:.2%}")
k2.metric("Annualized Volatility", f"{report.annual_volatility:.2%}")
k3.metric("Sharpe Ratio", f"{report.sharpe_ratio:.2f}")
k4.metric("Sortino Ratio", f"{report.sortino_ratio:.2f}")
k5.metric("Max Drawdown", f"{report.max_drawdown:.2%}")

st.divider()

# --- Tail Risk Comparison Table ---
st.subheader("95% Value at Risk (VaR) & Expected Shortfall (CVaR)")
var_df = pd.DataFrame(
    {
        "Methodology": [
            "1-Day Historical (Empirical)",
            "1-Day Parametric (Gaussian)",
            f"{horizon_days}-Day Monte Carlo Horizon",
        ],
        "95% VaR (%)": [
            f"{report.hist_var_95:.2%}",
            f"{report.param_var_95:.2%}",
            f"{report.mc_var_95:.2%}",
        ],
        "95% VaR (INR)": [
            f"₹{report.hist_var_95 * initial_capital:,.0f}",
            f"₹{report.param_var_95 * initial_capital:,.0f}",
            f"₹{report.mc_var_95 * initial_capital:,.0f}",
        ],
        "95% CVaR / Expected Shortfall (%)": [
            f"{report.hist_cvar_95:.2%}",
            "—",
            f"{report.mc_cvar_95:.2%}",
        ],
        "95% CVaR (INR)": [
            f"₹{report.hist_cvar_95 * initial_capital:,.0f}",
            "—",
            f"₹{report.mc_cvar_95 * initial_capital:,.0f}",
        ],
    }
)
st.dataframe(var_df, use_container_width=True, hide_index=True)

# --- Charts Row 1: Monte Carlo Fan Chart ---
st.subheader(f"Monte Carlo Wealth Projection ({n_sims:,} Paths over {horizon_days} Trading Days)")
paths = report.simulated_paths
days_axis = np.arange(paths.shape[1])

p05 = np.percentile(paths, 5, axis=0)
p25 = np.percentile(paths, 25, axis=0)
p50 = np.percentile(paths, 50, axis=0)
p75 = np.percentile(paths, 75, axis=0)
p95 = np.percentile(paths, 95, axis=0)

fig_fan = go.Figure()
# 5th–95th band
fig_fan.add_trace(go.Scatter(x=days_axis, y=p95, mode="lines", line=dict(width=0), showlegend=False))
fig_fan.add_trace(
    go.Scatter(
        x=days_axis,
        y=p05,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(31, 119, 180, 0.15)",
        name="5th–95th Percentile Band",
    )
)
# 25th–75th band
fig_fan.add_trace(go.Scatter(x=days_axis, y=p75, mode="lines", line=dict(width=0), showlegend=False))
fig_fan.add_trace(
    go.Scatter(
        x=days_axis,
        y=p25,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(31, 119, 180, 0.30)",
        name="25th–75th Interquartile Band",
    )
)
# Sample paths
for idx in range(min(40, paths.shape[0])):
    fig_fan.add_trace(
        go.Scatter(
            x=days_axis,
            y=paths[idx],
            mode="lines",
            line=dict(color="rgba(150, 150, 150, 0.18)", width=1),
            showlegend=False,
        )
    )
# Median trajectory
fig_fan.add_trace(
    go.Scatter(
        x=days_axis,
        y=p50,
        mode="lines",
        line=dict(color="#00CC96", width=3),
        name=f"Median Terminal Value (₹{report.median_terminal_value:,.0f})",
    )
)
fig_fan.update_layout(
    xaxis_title="Trading Days Forward",
    yaxis_title="Portfolio Value (INR)",
    hovermode="x unified",
    height=440,
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig_fan, use_container_width=True)

# --- Charts Row 2: Terminal Distribution + Correlation Matrix ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Terminal Portfolio Value Distribution")
    terminal_vals = paths[:, -1]
    var_threshold_val = initial_capital * (1.0 - report.mc_var_95)
    cvar_threshold_val = initial_capital * (1.0 - report.mc_cvar_95)

    fig_hist = px.histogram(
        x=terminal_vals,
        nbins=60,
        labels={"x": "Terminal Value (INR)", "y": "Simulation Count"},
        color_discrete_sequence=["#636EFA"],
    )
    fig_hist.add_vline(
        x=var_threshold_val,
        line_dash="dash",
        line_color="#FFA15A",
        annotation_text=f"95% VaR: ₹{var_threshold_val:,.0f}",
        annotation_position="top right",
    )
    fig_hist.add_vline(
        x=cvar_threshold_val,
        line_dash="solid",
        line_color="#EF553B",
        annotation_text=f"95% CVaR: ₹{cvar_threshold_val:,.0f}",
        annotation_position="top left",
    )
    fig_hist.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20), showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    st.subheader("Asset Daily Log-Return Correlation")
    log_rets = compute_log_returns(prices)
    corr_matrix = log_rets.corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    fig_corr.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_corr, use_container_width=True)