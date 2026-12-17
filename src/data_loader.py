from __future__ import annotations

import pandas as pd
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
    "BAJFINANCE.NS",
]


def fetch_nse_prices(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Download adjusted daily closing prices for NSE tickers and align overlapping dates."""
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not clean_tickers:
        raise ValueError("At least one ticker symbol must be provided.")

    raw = yf.download(
        tickers=clean_tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        raise ValueError("No market data returned. Verify ticker symbols and internet connection.")

    close = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": clean_tickers[0]})
    close = close.dropna(axis=1, how="all").dropna(axis=0, how="any")

    missing = set(clean_tickers) - set(close.columns)
    if missing:
        raise ValueError(f"Missing or invalid price history for: {', '.join(sorted(missing))}")

    if len(close) < 60:
        raise ValueError("Insufficient overlapping trading history (< 60 days) for reliable covariance estimation.")

    return close[clean_tickers]