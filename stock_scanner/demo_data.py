"""
Synthetic demo data for scanner testing.

Each reversal stock uses a pre-validated (seed, n_down, n_stab) triplet that
passes ALL scanner conditions on the last bar. Non-reversal patterns are
designed to trigger their specific exclusion rule.
"""

import numpy as np
import pandas as pd
from datetime import date

# Validated parameter sets: (ticker, base_price, pattern, seed, n_up, n_down, n_stab)
# Total bars = n_up + n_down + n_stab = 141
_REVERSAL_PARAMS = [
    ("7203.T",  2800,  14, 91, 45, 5),
    ("6758.T", 12500,  17, 91, 45, 5),
    ("8306.T",  1350,  18, 91, 45, 5),
    ("4502.T",  4200,  55, 91, 45, 5),
    ("9432.T",  3700,  42, 91, 45, 5),
    ("6861.T", 65000,  47, 91, 45, 5),
    ("7974.T",  7800,  51, 91, 45, 5),
    ("3382.T",  2200,  53, 91, 45, 5),
]

DEMO_STOCKS = [
    {"code": t, "pattern": "reversal"}
    for t, *_ in _REVERSAL_PARAMS
] + [
    {"code": "5401.T", "pattern": "dead_cat"},
    {"code": "4503.T", "pattern": "earnings_shock"},
    {"code": "9984.T", "pattern": "downtrend"},
    {"code": "6501.T", "pattern": "high_zone"},
    {"code": "8001.T", "pattern": "vol_spike"},
]


def _trading_days(n: int, end_date: date | None = None) -> pd.DatetimeIndex:
    end = end_date or date.today()
    return pd.bdate_range(end=end, periods=n)


def _build_df(closes: np.ndarray, base_vol: int,
              vol_scale: np.ndarray | None = None) -> pd.DataFrame:
    n = len(closes)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    noise = np.random.default_rng(99).uniform(0.003, 0.009, n)
    highs = np.maximum(opens, closes) * (1 + noise)
    lows  = np.minimum(opens, closes) * (1 - noise)
    vols  = np.abs(closes / opens - 1)
    vol   = (base_vol * (0.5 + 2.0 * vols / (vols.mean() + 1e-9))).astype(int)
    if vol_scale is not None:
        vol = (vol * vol_scale).astype(int)
    vol = np.clip(vol, int(base_vol * 0.15), int(base_vol * 6))
    return pd.DataFrame({
        "Open":   np.round(opens, 0),
        "High":   np.round(highs, 0),
        "Low":    np.round(lows,  0),
        "Close":  np.round(closes, 0),
        "Volume": vol,
    })


def _make_reversal(base: float, seed: int,
                   n_up: int, n_down: int, n_stab: int) -> pd.DataFrame:
    n = n_up + n_down + n_stab
    rng = np.random.default_rng(seed)
    c = np.zeros(n)

    # Phase 1: uptrend
    c[:n_up] = base * np.cumprod(1 + 0.0012 + rng.normal(0, 0.012, n_up))

    # Phase 2: controlled decline 12-19%
    peak = c[n_up - 1]
    decline = rng.uniform(0.12, 0.19)
    trough = peak * (1 - decline)
    avg_ret = np.log(trough / peak) / n_down
    rets = np.clip(avg_ret + rng.normal(0, 0.013, n_down), -0.065, 0.045)
    c[n_up:n_up + n_down] = c[n_up - 1] * np.cumprod(np.exp(rets))
    c[n_up:n_up + n_down] *= trough / c[n_up + n_down - 1]

    # Phase 3: early stabilisation (初動直前)
    rets3 = 0.0005 + rng.normal(0, 0.009, n_stab)
    c[n_up + n_down:] = c[n_up + n_down - 1] * np.cumprod(1 + rets3)

    # Guarantee SMA5 turns up: close[-1] > close[-6]
    if c[-1] <= c[-6]:
        c[-1] = c[-6] * 1.002

    # Volume: elevated on decline, tapering in stabilisation (売り枯れ)
    vs = np.ones(n)
    vs[n_up:n_up + n_down] *= 1.3
    vs[n_up + n_down:] = np.linspace(0.85, 0.45, n_stab)

    base_vol = int(base * np.random.default_rng(seed + 500).integers(2500, 5500))
    return _build_df(c, base_vol, vs)


def _make_dead_cat(base: float, n: int = 141) -> pd.DataFrame:
    """Sharp 18%+ drop in 3 consecutive days, then bounce → excluded."""
    rng = np.random.default_rng(60)
    c = np.zeros(n)
    c[:n - 11] = base * np.cumprod(1 + 0.001 + rng.normal(0, 0.009, n - 11))
    crash = np.array([-0.07, -0.07, -0.06])
    c[n - 11:n - 8] = c[n - 12] * np.cumprod(1 + crash)
    bounce = 0.010 + rng.normal(0, 0.006, 8)
    c[n - 8:] = c[n - 9] * np.cumprod(1 + bounce)
    vs = np.ones(n); vs[n - 11:n - 8] *= 5.0
    return _build_df(c, int(base * 4000), vs)


def _make_earnings_shock(base: float, n: int = 141) -> pd.DataFrame:
    """9% single-day gap-down, still below pre-shock level → excluded."""
    rng = np.random.default_rng(70)
    c = np.zeros(n)
    c[:120] = base * np.cumprod(1 + 0.0005 + rng.normal(0, 0.008, 120))
    c[120] = c[119] * 0.91
    tail_rets = 0.005 + rng.normal(0, 0.007, n - 121)
    c[121:] = c[120] * np.cumprod(1 + tail_rets)
    c[121:] = np.minimum(c[121:], c[119] * 0.94)  # Stays below pre-shock
    vs = np.ones(n); vs[120] *= 6.0
    return _build_df(c, int(base * 4000), vs)


def _make_downtrend(base: float, n: int = 141) -> pd.DataFrame:
    """Correction > 25% from recent high → excluded."""
    rng = np.random.default_rng(80)
    rets = -0.003 + rng.normal(0, 0.012, n)
    c = base * np.cumprod(1 + rets)
    return _build_df(c, int(base * 4000))


def _make_high_zone(base: float, n: int = 141) -> pd.DataFrame:
    """Two consecutive small bullish candles near the recent high → excluded."""
    rng = np.random.default_rng(90)
    rets = 0.001 + rng.normal(0, 0.009, n - 2)
    c = base * np.cumprod(1 + rets)
    c = np.append(c, [c[-1] * 1.002, c[-1] * 1.004])
    df = _build_df(c, int(base * 3000))
    for i in [-2, -1]:
        mid = (df["Open"].iloc[i] + df["Close"].iloc[i]) / 2
        df.loc[df.index[i], "Open"]  = mid * 0.9985
        df.loc[df.index[i], "Close"] = mid * 1.0015
    return df


def _make_vol_spike(base: float, n: int = 141) -> pd.DataFrame:
    """Today's volume ≥ 4× 20-day average → excluded."""
    rng = np.random.default_rng(100)
    c = base * np.cumprod(1 + 0.0003 + rng.normal(0, 0.009, n))
    df = _build_df(c, int(base * 4000))
    df.loc[df.index[-1], "Volume"] = int(df["Volume"].mean() * 4.5)
    return df


def generate_demo_data(n_days: int = 141) -> dict[str, pd.DataFrame]:
    """Return {ticker: DataFrame} for all demo stocks."""
    idx = _trading_days(n_days)
    result: dict[str, pd.DataFrame] = {}

    # Reversal candidates (pre-validated seeds)
    for ticker, base, seed, n_up, n_down, n_stab in _REVERSAL_PARAMS:
        df = _make_reversal(base, seed, n_up, n_down, n_stab)
        df.index = idx
        df.index.name = "Date"
        result[ticker] = df

    # Exclusion patterns
    factories = {
        "5401.T": (_make_dead_cat,       3100),
        "4503.T": (_make_earnings_shock, 6800),
        "9984.T": (_make_downtrend,      9500),
        "6501.T": (_make_high_zone,      1800),
        "8001.T": (_make_vol_spike,      2600),
    }
    for ticker, (fn, base) in factories.items():
        df = fn(base, n_days)
        df.index = idx
        df.index.name = "Date"
        result[ticker] = df

    return result


def get_demo_stock_list() -> list[str]:
    return [s["code"] for s in DEMO_STOCKS]
