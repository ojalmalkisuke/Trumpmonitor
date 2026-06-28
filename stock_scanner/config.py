"""Scanner configuration - all thresholds in one place."""

SCAN_CONFIG = {
    # RSI conditions
    "rsi_min": 30,          # Lower bound (oversold)
    "rsi_max": 55,          # Upper bound (not yet overbought)

    # 25-day MA deviation
    "ma25_dev_min": -5.0,   # % - lower bound
    "ma25_dev_max": 5.0,    # % - upper bound

    # Correction from recent high
    "correction_min": 10.0, # % - minimum correction
    "correction_max": 25.0, # % - maximum correction
    "recent_high_days": 60, # days to look back for recent high

    # Volume
    "volume_spike_threshold": 3.0,  # Exclude if volume > Nx average
    "volume_avg_days": 20,           # Days for volume average

    # Minimum quality filters
    "min_price": 200,        # JPY - minimum stock price
    "min_avg_volume": 50000, # Minimum average daily volume

    # Data fetching
    "data_period": "6mo",   # yfinance period
    "min_data_days": 35,    # Minimum days of history required
    "fetch_workers": 5,     # Parallel download threads

    # Dead cat bounce detection
    "dead_cat_drop_threshold": 0.15,   # 15% drop triggers DCB check
    "dead_cat_bounce_min": 0.03,       # 3% bounce after sharp drop = suspicious

    # Earnings shock detection
    "earnings_shock_drop": 0.07,       # 7% single-day drop = possible shock

    # High zone (for small bullish candle exclusion)
    "near_high_threshold": 0.05,       # Within 5% of recent high
    "small_candle_body_pct": 0.015,    # 1.5% body = small candle
}
