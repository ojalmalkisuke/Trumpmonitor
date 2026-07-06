"""Generates synthetic OHLCV data so the feature/model/backtest pipeline can
be exercised offline, without hitting Yahoo Finance. Useful for unit tests
and for demoing this project in network-restricted environments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(
    n_days: int = 500,
    start_price: float = 1000.0,
    seed: int = 0,
    drift: float = 0.0003,
    volatility: float = 0.015,
    surge_prob: float = 0.02,
    surge_size: float = 0.10,
) -> pd.DataFrame:
    """Random-walk close prices with occasional injected "surge" days so the
    surge classifier has positive examples to learn from, plus open/high/low
    derived from an intraday noise model and volume correlated with |return|.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)

    daily_ret = rng.normal(drift, volatility, n_days)
    surge_days = rng.random(n_days) < surge_prob
    daily_ret[surge_days] += surge_size

    close = start_price * np.cumprod(1 + daily_ret)
    open_ = close * (1 + rng.normal(0, volatility * 0.3, n_days))
    intraday_range = np.abs(rng.normal(0, volatility * 0.6, n_days))
    high = np.maximum(open_, close) * (1 + intraday_range)
    low = np.minimum(open_, close) * (1 - intraday_range)
    base_volume = 1_000_000
    volume = (base_volume * (1 + 5 * np.abs(daily_ret)) * rng.uniform(0.7, 1.3, n_days)).astype(int)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    df.index.name = "date"
    return df


def generate_synthetic_universe(tickers: list[str], **kwargs) -> dict[str, pd.DataFrame]:
    return {t: generate_synthetic_ohlcv(seed=i, **kwargs) for i, t in enumerate(tickers)}
