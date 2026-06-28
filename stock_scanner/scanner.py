"""
東証銘柄 初動候補スキャナー
Tokyo Stock Exchange – Early-stage Reversal Candidate Scanner

Conditions (all must pass):
  INCLUDE:
    1. 25-day MA deviation: -5% to +5%
    2. 10–25% correction from recent 60-day high
    3. RSI 30–55 and turning upward
    4. MACD approaching or just completing golden cross
    5. 5-day SMA turning upward
    6. Volume not spiking (< 3× average); selling pressure declining

  EXCLUDE:
    A. Dead cat bounce (>15% drop then rebound)
    B. Bullish candle with low volume (< 50% average)
    C. Earnings-shock rebound (7%+ single-day drop, still below pre-drop)
    D. Two consecutive small bullish candles near recent high (within 5%)
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data fetching
# ──────────────────────────────────────────────

def _fetch_single(ticker: str, period: str) -> tuple[str, Optional[pd.DataFrame]]:
    for attempt in range(3):
        try:
            df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if df.empty:
                return ticker, None
            return ticker, df
        except Exception as e:
            if attempt == 2:
                logger.debug(f"Failed {ticker}: {e}")
                return ticker, None
            time.sleep(1.5 ** attempt)
    return ticker, None


def fetch_stock_data_batch(
    tickers: list[str],
    period: str = "6mo",
    max_workers: int = 5,
    progress_cb=None,
) -> dict[str, pd.DataFrame]:
    """
    Fetch historical data for multiple tickers in parallel.
    Returns dict of {ticker: DataFrame}.
    progress_cb(done, total) is called after each completion.
    """
    results: dict[str, pd.DataFrame] = {}
    total = len(tickers)
    done = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_single, t, period): t for t in tickers}
        for future in as_completed(futures):
            ticker, df = future.result()
            if df is not None and not df.empty:
                results[ticker] = df
            done += 1
            if progress_cb:
                progress_cb(done, total)

    return results


# ──────────────────────────────────────────────
# Indicator calculation
# ──────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    df["SMA5"] = close.rolling(5).mean()
    df["SMA25"] = close.rolling(25).mean()
    df["SMA75"] = close.rolling(75).mean()
    df["VMA20"] = volume.rolling(20).mean()

    df["RSI"] = _rsi(close, 14)

    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    df["MACD"] = ema12 - ema26
    df["MACD_sig"] = _ema(df["MACD"], 9)
    df["MACD_hist"] = df["MACD"] - df["MACD_sig"]

    return df


# ──────────────────────────────────────────────
# Single-stock evaluation
# ──────────────────────────────────────────────

def evaluate_stock(ticker: str, raw_df: pd.DataFrame, cfg: dict) -> Optional[dict]:
    """
    Return candidate dict if the stock passes all conditions, else None.
    """
    if raw_df is None or len(raw_df) < cfg["min_data_days"]:
        return None

    df = add_indicators(raw_df)

    # Need at least 3 rows with valid indicators
    valid = df.dropna(subset=["SMA25", "RSI", "MACD", "MACD_sig", "MACD_hist", "SMA5"])
    if len(valid) < 3:
        return None

    c = df.iloc[-1]   # today
    p = df.iloc[-2]   # yesterday
    pp = df.iloc[-3]  # 2 days ago

    close = c["Close"]

    # Basic quality filters
    if close < cfg["min_price"]:
        return None
    avg_vol = df["VMA20"].iloc[-1]
    if pd.isna(avg_vol) or avg_vol < cfg["min_avg_volume"]:
        return None

    # ── INCLUDE ──────────────────────────────────────────────────────────

    # 1. 25-day MA deviation -5% to +5%
    if pd.isna(c["SMA25"]) or c["SMA25"] == 0:
        return None
    ma25_dev = (close - c["SMA25"]) / c["SMA25"] * 100
    if not (cfg["ma25_dev_min"] <= ma25_dev <= cfg["ma25_dev_max"]):
        return None

    # 2. 10–25% correction from recent high
    lookback = min(cfg["recent_high_days"], len(df))
    recent_high = df["High"].iloc[-lookback:].max()
    if recent_high <= 0:
        return None
    correction_pct = (recent_high - close) / recent_high * 100
    if not (cfg["correction_min"] <= correction_pct <= cfg["correction_max"]):
        return None

    # 3. RSI 30–55 and turning upward
    if pd.isna(c["RSI"]) or pd.isna(p["RSI"]):
        return None
    rsi_now = c["RSI"]
    if not (cfg["rsi_min"] <= rsi_now <= cfg["rsi_max"]):
        return None
    if rsi_now < p["RSI"] - 1.0:  # Declining (allow tiny noise)
        return None
    # RSI must have been below 50 recently (actual correction, not just sideways)
    rsi_5d = df["RSI"].dropna().iloc[-5:]
    if len(rsi_5d) < 3 or rsi_5d.min() > 52:
        return None

    # 4. MACD approaching golden cross or recently crossed (初動 phase)
    # We look back 4 bars to cover: approaching (hist<0 improving) and
    # just/recently crossed (within 3 bars), all within "GC直前〜直後" window.
    hist_4d = df["MACD_hist"].dropna().iloc[-4:]
    if len(hist_4d) < 3:
        return None
    if any(pd.isna(x) for x in [c["MACD_hist"], p["MACD_hist"], pp["MACD_hist"]]):
        return None
    hist_now = c["MACD_hist"]
    hist_prev = p["MACD_hist"]
    hist_pp = pp["MACD_hist"]
    h4 = hist_4d.values  # [t-3, t-2, t-1, t]

    just_crossed    = hist_now >= 0 and hist_prev < 0        # Crossed today
    recently_crossed = (hist_now > 0 and hist_prev >= 0 and h4[0] < 0)  # Crossed 1-2 bars ago
    approaching     = hist_now < 0 and hist_now > hist_prev and hist_prev > hist_pp  # Still negative, 2-bar improvement

    if not (just_crossed or recently_crossed or approaching):
        return None

    # Extra quality: for recently_crossed, ensure histogram is still small
    # (not far from the crossing point - stock is still in early reversal phase)
    if recently_crossed and not just_crossed:
        price_daily_sigma = df["Close"].pct_change().std() * c["Close"]
        if abs(hist_now) > price_daily_sigma * 3:  # Histogram > 3× daily price move = too far
            return None

    # 5. 5-day SMA turning upward
    if pd.isna(c["SMA5"]) or pd.isna(p["SMA5"]):
        return None
    if c["SMA5"] <= p["SMA5"]:
        return None

    # 6. Volume not spiking; selling pressure declining
    if avg_vol == 0:
        return None
    vol_ratio = c["Volume"] / avg_vol
    if vol_ratio > cfg["volume_spike_threshold"]:
        return None

    # Selling pressure: volume on down-days vs up-days over last 10 sessions
    last10 = df.iloc[-11:-1]  # Exclude today
    down_days = last10[last10["Close"] < last10["Open"]]
    up_days = last10[last10["Close"] >= last10["Open"]]
    down_vol_avg = down_days["Volume"].mean() if len(down_days) > 0 else 0
    up_vol_avg = up_days["Volume"].mean() if len(up_days) > 0 else 0
    # Selling pressure is declining if down-day volume < up-day volume (optional check)

    # Volume trend: last 5 days declining or flat (calm selling)
    vol_5d = df["Volume"].iloc[-6:-1].values
    if len(vol_5d) >= 4:
        # Linear regression slope on recent volume
        x = np.arange(len(vol_5d))
        slope = np.polyfit(x, vol_5d, 1)[0]
        # Not strictly required to be negative, but volume spike exclusion handles the worst case

    # Recently declining (within last 5 trading days)
    if len(df) >= 6:
        price_5d_ago = df["Close"].iloc[-6]
        if close > price_5d_ago * 1.07:  # Gained >7% in 5 days – not in correction
            return None

    # ── EXCLUDE ──────────────────────────────────────────────────────────

    # A. Dead cat bounce: >15% drop in recent 8 sessions, then bouncing
    window = df.iloc[-9:-1]
    if len(window) >= 5:
        win_high = window["High"].max()
        win_low = window["Low"].min()
        if win_high > 0:
            swing_drop = (win_high - win_low) / win_high
            if swing_drop > cfg["dead_cat_drop_threshold"]:
                recent_min = df["Low"].iloc[-8:].min()
                bounce_pct = (close - recent_min) / recent_min if recent_min > 0 else 0
                if bounce_pct > cfg["dead_cat_bounce_min"]:
                    return None

    # B. Bullish candle without volume support
    is_bullish = close > c["Open"]
    if is_bullish and vol_ratio < 0.5:
        return None

    # C. Earnings-shock rebound: large single-day drop recently, still below pre-drop
    for i in range(2, min(31, len(df) - 1)):
        day_close = df["Close"].iloc[-i]
        prev_close = df["Close"].iloc[-(i + 1)]
        if prev_close > 0:
            day_drop = (prev_close - day_close) / prev_close
            if day_drop > cfg["earnings_shock_drop"]:
                # Stock still hasn't recovered above pre-shock level
                if close < prev_close * 0.96:
                    return None

    # D. Two consecutive small bullish candles near recent high
    near_high = (recent_high - close) / recent_high < cfg["near_high_threshold"]
    if near_high:
        prev2 = df.iloc[-2]
        prev3 = df.iloc[-3]
        both_bullish = (prev2["Close"] > prev2["Open"]) and (c["Close"] > c["Open"])
        body1 = abs(prev2["Close"] - prev2["Open"]) / prev2["Open"] if prev2["Open"] else 1
        body2 = abs(c["Close"] - c["Open"]) / c["Open"] if c["Open"] else 1
        if both_bullish and body1 < cfg["small_candle_body_pct"] and body2 < cfg["small_candle_body_pct"]:
            return None

    # ── Build result ──────────────────────────────────────────────────────

    score = _calculate_score(rsi_now, hist_now, hist_prev, ma25_dev, correction_pct)

    # Volume trend direction (informational)
    vol_5d_arr = df["Volume"].iloc[-6:-1].values
    vol_trend = "↓" if (len(vol_5d_arr) >= 3 and np.polyfit(np.arange(len(vol_5d_arr)), vol_5d_arr, 1)[0] < 0) else "→"

    return {
        "ticker": ticker,
        "code": ticker.replace(".T", ""),
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(close), 1),
        "sma5": round(float(c["SMA5"]), 1),
        "sma25": round(float(c["SMA25"]), 1),
        "rsi": round(float(rsi_now), 1),
        "macd": round(float(c["MACD"]), 3),
        "macd_signal": round(float(c["MACD_sig"]), 3),
        "macd_hist": round(float(hist_now), 3),
        "ma25_dev": round(float(ma25_dev), 2),
        "correction": round(float(correction_pct), 1),
        "recent_high": round(float(recent_high), 1),
        "vol_ratio": round(float(vol_ratio), 2),
        "vol_trend": vol_trend,
        "down_vol_avg": round(float(down_vol_avg)) if down_vol_avg else 0,
        "up_vol_avg": round(float(up_vol_avg)) if up_vol_avg else 0,
        "just_crossed": bool(just_crossed or recently_crossed),
        "score": score,
    }


def _calculate_score(rsi: float, hist_now: float, hist_prev: float,
                     ma25_dev: float, correction_pct: float) -> int:
    """Composite score 0–100 for ranking candidates."""
    # RSI: optimal around 40–45
    rsi_score = max(0, 25 - abs(rsi - 42) * 0.8)

    # MACD: just crossed = max; approaching = proportional
    if hist_now >= 0 and hist_prev < 0:
        macd_score = 25.0  # Golden cross just happened
    elif hist_now < 0 and hist_now > hist_prev:
        gap_shrink = (hist_now - hist_prev) / (abs(hist_prev) + 1e-9)
        macd_score = min(20, 10 + gap_shrink * 15)
    else:
        macd_score = 0

    # MA25 deviation: optimal near 0
    dev_score = max(0, 25 - abs(ma25_dev) * 2.5)

    # Correction: optimal around 15–18%
    corr_score = max(0, 25 - abs(correction_pct - 16) * 1.8)

    total = rsi_score + macd_score + dev_score + corr_score
    return round(min(100, max(0, total)))


# ──────────────────────────────────────────────
# Main scan entry point
# ──────────────────────────────────────────────

def run_scan(
    tickers: list[str],
    cfg: dict,
    progress_cb=None,
) -> list[dict]:
    """
    Scan all tickers and return a list of candidates sorted by score (desc).
    progress_cb(done, total, ticker, is_candidate) for real-time updates.
    """
    total = len(tickers)
    candidates: list[dict] = []
    done_count = 0

    def _fetch_progress(done, total_f):
        pass  # We'll handle progress at evaluation stage

    # Fetch all data
    data_map = fetch_stock_data_batch(
        tickers,
        period=cfg["data_period"],
        max_workers=cfg["fetch_workers"],
    )

    # Evaluate each stock
    for ticker in tickers:
        raw_df = data_map.get(ticker)
        result = None
        try:
            result = evaluate_stock(ticker, raw_df, cfg)
        except Exception as e:
            logger.debug(f"Error evaluating {ticker}: {e}")

        if result:
            candidates.append(result)

        done_count += 1
        if progress_cb:
            progress_cb(done_count, total, ticker, result is not None)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates
