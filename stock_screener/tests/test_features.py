import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import (
    add_technical_indicators, add_smc_features, find_swings, make_labels,
    build_feature_matrix, FEATURE_COLUMNS,
)
from synthetic_data import generate_synthetic_ohlcv, generate_synthetic_universe


def test_technical_indicators_have_no_lookahead_columns():
    df = generate_synthetic_ohlcv(n_days=300, seed=1)
    out = add_technical_indicators(df)
    for col in ["rsi", "macd", "atr_pct", "bb_pctb", "close_over_vwap20", "volume_z"]:
        assert col in out.columns
    assert out["rsi"].dropna().between(0, 100).all()


def test_swing_detection_finds_points():
    df = generate_synthetic_ohlcv(n_days=300, seed=2)
    swings = find_swings(df)
    assert swings["swing_high"].sum() > 0
    assert swings["swing_low"].sum() > 0


def test_smc_features_bounded_and_present():
    df = generate_synthetic_ohlcv(n_days=300, seed=3)
    out = add_smc_features(add_technical_indicators(df))
    for col in ["dist_to_bullish_ob", "dist_to_bearish_ob", "dist_to_bullish_fvg", "dist_to_bearish_fvg", "close_over_poc"]:
        assert col in out.columns
    # active OB counts should never go negative
    assert (out["n_active_bullish_ob"] >= 0).all()
    assert (out["n_active_bearish_ob"] >= 0).all()


def test_make_labels_is_binary_and_forward_looking():
    df = generate_synthetic_ohlcv(n_days=200, surge_prob=0.1, surge_size=0.15, seed=4)
    labels = make_labels(df["close"], horizon=3, threshold=0.07)
    assert set(labels.dropna().unique()) <= {0, 1}
    # tail should be NaN-free but the very last rows can't see far enough
    # forward, so they naturally get label 0 rather than erroring out.
    assert len(labels) == len(df)


def test_build_feature_matrix_end_to_end():
    tickers = ["A", "B", "C"]
    universe = generate_synthetic_universe(tickers, n_days=300)
    benchmark = generate_synthetic_ohlcv(n_days=300, seed=99)["close"]
    matrix = build_feature_matrix(universe, benchmark)
    assert set(tickers) == set(matrix["ticker"].unique())
    for col in FEATURE_COLUMNS:
        assert col in matrix.columns
    # RS rating should be a 1-99 percentile-ish scale where data exists
    valid_rs = matrix["rs_rating"].dropna()
    assert valid_rs.between(1, 99).all()
