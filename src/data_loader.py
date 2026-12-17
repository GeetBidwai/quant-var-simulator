from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf

DEFAULT_NSE_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "SUNPHARMA.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "LT.NS",
    "TATAMOTORS.NS",
]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_nse_prices(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """
    Download dividend- and split-adjusted closing prices for NSE tickers via yfinance.
    """
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    if len(clean_tickers) < 2:
        raise ValueError("Select at least 2 NSE tickers to model portfolio correlation.")

    raw = yf.download(
        tickers=clean_tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise ValueError("No market data returned. Check ticker symbols (e.g., RELIANCE.NS).")

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(raw.columns, pd.MultiIndex) and len(clean_tickers) == 1:
        close.columns = clean_tickers

    # Drop tickers with entirely missing data and align overlapping trading dates
    close = close.dropna(axis=1, how="all").ffill().dropna()

    missing = set(clean_tickers) - set(close.columns)
    if missing:
        raise ValueError(f"Could not fetch data for: {', '.join(sorted(missing))}")

    if len(close) < 60:
        raise ValueError("Insufficient overlapping trading history (need at least 60 trading days).")

    return close[clean_tickers]