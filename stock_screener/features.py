"""Feature engineering: classic technical indicators, RS Rating, and a
simplified Smart-Money-Concepts (SMC) toolkit — swing structure, Order
Blocks ("逆問題OB": the zone implied by working backwards from an impulsive
move), Fair Value Gaps, and an approximate Volume Profile POC.

All functions take/return plain pandas objects so they can be unit tested
against synthetic data without any network access.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# Classic technical indicators
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = config.RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": macd_line - signal_line})


def atr(df: pd.DataFrame, period: int = config.ATR_PERIOD) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def bollinger_bands(close: pd.Series, window: int = config.BB_WINDOW, num_std: float = config.BB_STD) -> pd.DataFrame:
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    return pd.DataFrame({
        "bb_mid": mid,
        "bb_upper": mid + num_std * std,
        "bb_lower": mid - num_std * std,
        "bb_pctb": (close - (mid - num_std * std)) / (2 * num_std * std).replace(0, np.nan),
    })


def rolling_vwap(df: pd.DataFrame, window: int = 20) -> pd.Series:
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv = typical * df["volume"]
    return pv.rolling(window).sum() / df["volume"].rolling(window).sum()


def volume_zscore(volume: pd.Series, window: int = config.VOLUME_Z_WINDOW) -> pd.Series:
    mean = volume.rolling(window).mean()
    std = volume.rolling(window).std()
    return (volume - mean) / std.replace(0, np.nan)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for w in config.SMA_WINDOWS:
        out[f"sma_{w}"] = out["close"].rolling(w).mean()
        out[f"close_over_sma_{w}"] = out["close"] / out[f"sma_{w}"] - 1
    for w in config.EMA_WINDOWS:
        out[f"ema_{w}"] = out["close"].ewm(span=w, adjust=False).mean()
    out["rsi"] = rsi(out["close"])
    out = out.join(macd(out["close"]))
    out["atr"] = atr(out)
    out["atr_pct"] = out["atr"] / out["close"]
    out = out.join(bollinger_bands(out["close"]))
    out["vwap20"] = rolling_vwap(out, 20)
    out["close_over_vwap20"] = out["close"] / out["vwap20"] - 1
    out["volume_z"] = volume_zscore(out["volume"])
    out["volume_chg_1d"] = out["volume"].pct_change()
    out["return_1d"] = out["close"].pct_change()
    out["return_5d"] = out["close"].pct_change(5)
    return out


# ---------------------------------------------------------------------------
# Relative Strength Rating (IBD-style, 1-99 percentile across the universe)
# ---------------------------------------------------------------------------

def relative_strength_raw(close: pd.Series, benchmark_close: pd.Series, window: int = config.RS_RATING_WINDOW) -> pd.Series:
    stock_ret = close / close.shift(window) - 1
    bench_ret = benchmark_close.reindex(close.index).ffill()
    bench_ret = bench_ret / bench_ret.shift(window) - 1
    return stock_ret - bench_ret


def rs_rating_cross_section(rs_raw: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Convert each ticker's raw relative-strength series into a 1-99
    percentile rank computed cross-sectionally (across tickers) per date."""
    wide = pd.DataFrame(rs_raw)
    ranked = wide.rank(axis=1, pct=True) * 98 + 1
    return {ticker: ranked[ticker] for ticker in wide.columns}


# ---------------------------------------------------------------------------
# Swing structure (fractals)
# ---------------------------------------------------------------------------

def find_swings(df: pd.DataFrame, lookback: int = config.SWING_LOOKBACK) -> pd.DataFrame:
    high, low = df["high"].values, df["low"].values
    n = len(df)
    swing_high = np.zeros(n, dtype=bool)
    swing_low = np.zeros(n, dtype=bool)
    for i in range(lookback, n - lookback):
        window_h = high[i - lookback:i + lookback + 1]
        window_l = low[i - lookback:i + lookback + 1]
        if high[i] == window_h.max() and np.argmax(window_h) == lookback:
            swing_high[i] = True
        if low[i] == window_l.min() and np.argmin(window_l) == lookback:
            swing_low[i] = True
    out = df.copy()
    out["swing_high"] = swing_high
    out["swing_low"] = swing_low
    return out


# ---------------------------------------------------------------------------
# Order Blocks — "逆問題OB": work backwards from an impulsive break-of-structure
# move to the last opposing candle, which becomes the implied institutional
# order zone.
# ---------------------------------------------------------------------------

def detect_order_blocks(df: pd.DataFrame, lookback: int = config.SWING_LOOKBACK, impulse_atr_mult: float = 1.5) -> pd.DataFrame:
    """Returns df with extra columns:
      dist_to_bullish_ob : % distance from close to nearest active bullish OB zone below price
      dist_to_bearish_ob : % distance from close to nearest active bearish OB zone above price
      n_active_bullish_ob / n_active_bearish_ob
    An OB zone is "active" until price closes back through the far side of
    the zone (mitigated) — a simplification of SMC invalidation rules.
    """
    swings = find_swings(df, lookback)
    atr_series = atr(df)
    close, open_, high, low = df["close"], df["open"], df["high"], df["low"]

    last_swing_high = np.nan
    last_swing_low = np.nan
    bullish_obs: list[dict] = []  # each: {"top", "bottom", "start_idx"}
    bearish_obs: list[dict] = []

    n = len(df)
    dist_bull = np.full(n, np.nan)
    dist_bear = np.full(n, np.nan)
    n_bull = np.zeros(n, dtype=int)
    n_bear = np.zeros(n, dtype=int)

    for i in range(n):
        c, o, h, l = close.iloc[i], open_.iloc[i], high.iloc[i], low.iloc[i]
        a = atr_series.iloc[i]

        # Bullish BOS: impulsive close above the last confirmed swing high.
        if not np.isnan(last_swing_high) and not np.isnan(a) and a > 0:
            if c > last_swing_high and (c - o) > impulse_atr_mult * a * 0.3:
                # walk backwards to the last bearish candle before this impulse
                j = i - 1
                while j >= 0 and close.iloc[j] >= open_.iloc[j]:
                    j -= 1
                if j >= 0:
                    bullish_obs.append({
                        "top": float(high.iloc[j]),
                        "bottom": float(low.iloc[j]),
                        "start_idx": j,
                    })

        # Bearish BOS: impulsive close below the last confirmed swing low.
        if not np.isnan(last_swing_low) and not np.isnan(a) and a > 0:
            if c < last_swing_low and (o - c) > impulse_atr_mult * a * 0.3:
                j = i - 1
                while j >= 0 and close.iloc[j] <= open_.iloc[j]:
                    j -= 1
                if j >= 0:
                    bearish_obs.append({
                        "top": float(high.iloc[j]),
                        "bottom": float(low.iloc[j]),
                        "start_idx": j,
                    })

        if swings["swing_high"].iloc[i]:
            last_swing_high = h
        if swings["swing_low"].iloc[i]:
            last_swing_low = l

        # Drop mitigated zones (price has closed back through the zone).
        bullish_obs = [z for z in bullish_obs if c >= z["bottom"] * 0.999 or i == z["start_idx"]]
        # keep zones where close hasn't broken *below* the bottom (invalidated)
        bullish_obs = [z for z in bullish_obs if not (c < z["bottom"] and i > z["start_idx"])]
        bearish_obs = [z for z in bearish_obs if not (c > z["top"] and i > z["start_idx"])]

        n_bull[i] = len(bullish_obs)
        n_bear[i] = len(bearish_obs)

        below = [z for z in bullish_obs if z["top"] <= c]
        if below:
            nearest = max(below, key=lambda z: z["top"])
            dist_bull[i] = c / nearest["top"] - 1
        above = [z for z in bearish_obs if z["bottom"] >= c]
        if above:
            nearest = min(above, key=lambda z: z["bottom"])
            dist_bear[i] = nearest["bottom"] / c - 1

    out = df.copy()
    out["dist_to_bullish_ob"] = dist_bull
    out["dist_to_bearish_ob"] = dist_bear
    out["n_active_bullish_ob"] = n_bull
    out["n_active_bearish_ob"] = n_bear
    return out


# ---------------------------------------------------------------------------
# Fair Value Gaps (3-candle imbalance)
# ---------------------------------------------------------------------------

def detect_fvg(df: pd.DataFrame, min_gap_pct: float = config.FVG_MIN_GAP_PCT) -> pd.DataFrame:
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    dist_bull_fvg = np.full(n, np.nan)
    dist_bear_fvg = np.full(n, np.nan)
    bull_zones: list[tuple[float, float]] = []  # (bottom, top)
    bear_zones: list[tuple[float, float]] = []

    for i in range(2, n):
        # bullish FVG: candle[i-2].high < candle[i].low
        if low[i] > high[i - 2] and (low[i] - high[i - 2]) / close[i] > min_gap_pct:
            bull_zones.append((high[i - 2], low[i]))
        # bearish FVG: candle[i-2].low > candle[i].high
        if high[i] < low[i - 2] and (low[i - 2] - high[i]) / close[i] > min_gap_pct:
            bear_zones.append((high[i], low[i - 2]))

        c = close[i]
        bull_zones = [z for z in bull_zones if c >= z[0]]
        bear_zones = [z for z in bear_zones if c <= z[1]]

        below = [z for z in bull_zones if z[1] <= c]
        if below:
            nearest = max(below, key=lambda z: z[1])
            dist_bull_fvg[i] = c / nearest[1] - 1
        above = [z for z in bear_zones if z[0] >= c]
        if above:
            nearest = min(above, key=lambda z: z[0])
            dist_bear_fvg[i] = nearest[0] / c - 1

    out = df.copy()
    out["dist_to_bullish_fvg"] = dist_bull_fvg
    out["dist_to_bearish_fvg"] = dist_bear_fvg
    return out


# ---------------------------------------------------------------------------
# Approximate Volume Profile / Point of Control
# ---------------------------------------------------------------------------

def volume_profile_poc(df: pd.DataFrame, window: int = 20, bins: int = 20) -> pd.Series:
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    poc = pd.Series(index=df.index, dtype=float)
    for i in range(window, len(df)):
        sl = slice(i - window, i)
        lo, hi = low.iloc[sl].min(), high.iloc[sl].max()
        if hi <= lo:
            continue
        edges = np.linspace(lo, hi, bins + 1)
        bin_idx = np.clip(np.digitize(close.iloc[sl].values, edges) - 1, 0, bins - 1)
        vol_by_bin = np.zeros(bins)
        for b, v in zip(bin_idx, volume.iloc[sl].values):
            vol_by_bin[b] += v
        poc_bin = vol_by_bin.argmax()
        poc.iloc[i] = (edges[poc_bin] + edges[poc_bin + 1]) / 2
    return poc


def add_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    out = detect_order_blocks(df)
    out = detect_fvg(out)
    out["poc"] = volume_profile_poc(out)
    out["close_over_poc"] = out["close"] / out["poc"] - 1
    return out


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def make_labels(close: pd.Series, horizon: int = config.HORIZON_DAYS, threshold: float = config.SURGE_THRESHOLD) -> pd.Series:
    """1 if the max close over the next `horizon` days rises more than
    `threshold` above today's close, else 0. Uses forward-looking data by
    design (it's the training label) — never use as a feature."""
    fwd_max = close.shift(-1).rolling(horizon, min_periods=1).max().shift(-(horizon - 1))
    fwd_return = fwd_max / close - 1
    return (fwd_return > threshold).astype(int)


# ---------------------------------------------------------------------------
# Full per-ticker feature build
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "close_over_sma_5", "close_over_sma_25", "close_over_sma_75",
    "rsi", "macd", "macd_signal", "macd_hist",
    "atr_pct", "bb_pctb", "close_over_vwap20",
    "volume_z", "volume_chg_1d", "return_1d", "return_5d",
    "dist_to_bullish_ob", "dist_to_bearish_ob",
    "n_active_bullish_ob", "n_active_bearish_ob",
    "dist_to_bullish_fvg", "dist_to_bearish_fvg",
    "close_over_poc",
    "rs_rating",
]


def build_features_for_ticker(ohlcv: pd.DataFrame, benchmark_close: pd.Series) -> pd.DataFrame:
    df = add_technical_indicators(ohlcv)
    df = add_smc_features(df)
    df["rs_raw"] = relative_strength_raw(df["close"], benchmark_close)
    return df


def build_feature_matrix(
    ohlcv_by_ticker: dict[str, pd.DataFrame],
    benchmark_close: pd.Series,
    horizon: int = config.HORIZON_DAYS,
    threshold: float = config.SURGE_THRESHOLD,
) -> pd.DataFrame:
    """Builds a long-format (ticker, date) feature matrix with an ML label,
    including cross-sectional RS Rating."""
    per_ticker = {t: build_features_for_ticker(df, benchmark_close) for t, df in ohlcv_by_ticker.items()}

    rs_rating = rs_rating_cross_section({t: d["rs_raw"] for t, d in per_ticker.items()})
    for t in per_ticker:
        per_ticker[t]["rs_rating"] = rs_rating[t]
        per_ticker[t]["label"] = make_labels(per_ticker[t]["close"], horizon, threshold)

    frames = []
    for t, df in per_ticker.items():
        d = df.copy()
        d["ticker"] = t
        d["date"] = d.index
        frames.append(d)
    combined = pd.concat(frames, axis=0, ignore_index=True)
    return combined
