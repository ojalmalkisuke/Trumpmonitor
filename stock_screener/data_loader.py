"""Fetches OHLCV price data and fundamental ("EDB"-style) data, with a local
parquet cache so repeated screener runs don't re-hit the network.

Requires internet access to Yahoo Finance via `yfinance`. In network-locked
environments (e.g. this sandbox), use `synthetic_data.py` to exercise the
rest of the pipeline instead.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import CACHE_DIR

logger = logging.getLogger(__name__)


def _cache_path(ticker: str, period: str, interval: str) -> Path:
    safe = ticker.replace("^", "idx_").replace("/", "_")
    return CACHE_DIR / f"{safe}_{period}_{interval}.parquet"


def fetch_ohlcv(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    use_cache: bool = True,
    max_age_days: float = 1.0,
) -> pd.DataFrame:
    """Return an OHLCV DataFrame indexed by date with columns
    open/high/low/close/volume (lower-cased, single ticker)."""
    import yfinance as yf

    path = _cache_path(ticker, period, interval)
    if use_cache and path.exists():
        age_days = (pd.Timestamp.now() - pd.Timestamp(path.stat().st_mtime, unit="s")).total_seconds() / 86400
        if age_days < max_age_days:
            return pd.read_parquet(path)

    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data returned for {ticker!r}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [c.lower() for c in raw.columns]
    raw = raw[["open", "high", "low", "close", "volume"]].dropna()
    raw.index.name = "date"

    if use_cache:
        raw.to_parquet(path)
    return raw


def fetch_universe(tickers: list[str], **kwargs) -> dict[str, pd.DataFrame]:
    data = {}
    for ticker in tickers:
        try:
            data[ticker] = fetch_ohlcv(ticker, **kwargs)
        except Exception as exc:  # network hiccups, delisted tickers, etc.
            logger.warning("skipping %s: %s", ticker, exc)
    return data


def fetch_fundamentals(ticker: str) -> dict:
    """Pull a handful of fundamental fields from yfinance's `info` blob and
    derive a simple 0-100 "health score" composite (EDB-style)."""
    import yfinance as yf

    info = yf.Ticker(ticker).info or {}

    roe = info.get("returnOnEquity") or 0.0
    profit_margin = info.get("profitMargins") or 0.0
    revenue_growth = info.get("revenueGrowth") or 0.0
    debt_to_equity = info.get("debtToEquity") or 0.0
    per = info.get("trailingPE")
    pbr = info.get("priceToBook")

    # Simple weighted composite, each sub-score clipped to [0, 100].
    roe_score = min(max(roe * 400, 0), 100)  # 25% ROE -> 100
    margin_score = min(max(profit_margin * 500, 0), 100)  # 20% margin -> 100
    growth_score = min(max(revenue_growth * 250, 0), 100)  # 40% growth -> 100
    leverage_score = min(max(100 - debt_to_equity / 2, 0), 100)  # lower D/E is better

    health_score = 0.35 * roe_score + 0.25 * margin_score + 0.25 * growth_score + 0.15 * leverage_score

    return {
        "ticker": ticker,
        "roe": roe,
        "profit_margin": profit_margin,
        "revenue_growth": revenue_growth,
        "debt_to_equity": debt_to_equity,
        "per": per,
        "pbr": pbr,
        "health_score": round(health_score, 1),
        "short_percent_of_float": info.get("shortPercentOfFloat"),
        "short_ratio": info.get("shortRatio"),
    }


def fetch_fundamentals_universe(tickers: list[str]) -> dict[str, dict]:
    out = {}
    for ticker in tickers:
        try:
            out[ticker] = fetch_fundamentals(ticker)
        except Exception as exc:
            logger.warning("fundamentals unavailable for %s: %s", ticker, exc)
            out[ticker] = {"ticker": ticker, "health_score": 0.0}
    return out
