"""CLI: fetch data, build features, score with the trained ML model, apply
discretionary (EDB fundamentals / RS Rating / VWAP) filters, and print a
ranked candidate list.

Usage:
    python screener.py --tickers 7203.T 6758.T 9984.T --top 10
    python screener.py --tickers-file my_universe.txt --min-rs 80
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

import config
from data_loader import fetch_universe, fetch_ohlcv, fetch_fundamentals_universe
from features import build_feature_matrix
from model_trainer import load_model, predict_proba, train_final_model
from synthetic_data import generate_synthetic_universe, generate_synthetic_ohlcv


def apply_discretionary_filters(
    df: pd.DataFrame,
    min_rs: float = config.MIN_RS_RATING,
    min_health: float = config.MIN_HEALTH_SCORE,
    min_proba: float = config.MIN_SURGE_PROBA,
) -> pd.DataFrame:
    """EDB fundamentals + RS Rating + VWAP/5MA trend-position gate."""
    mask = (
        (df["surge_proba"] >= min_proba)
        & (df["rs_rating"] >= min_rs)
        & (df["health_score"] >= min_health)
        & (df["close_over_vwap20"] > 0)  # trading above rolling VWAP
        & (df["close_over_sma_5"] > -0.02)  # not far below the 5-day MA (pullback zone, not breakdown)
    )
    return df[mask]


def build_screening_table(
    tickers: list[str],
    model=None,
    min_rs: float = config.MIN_RS_RATING,
    min_health: float = config.MIN_HEALTH_SCORE,
    min_proba: float = config.MIN_SURGE_PROBA,
    top_n: int = 20,
    demo: bool = False,
) -> pd.DataFrame:
    if demo:
        # Offline mode: synthetic OHLCV instead of a live Yahoo Finance
        # fetch, for trying the pipeline without network access.
        ohlcv = generate_synthetic_universe(tickers, n_days=500)
        benchmark = generate_synthetic_ohlcv(n_days=500, seed=999)["close"]
        fundamentals = {t: {"health_score": 50.0 + 10 * (i % 5), "per": 15.0} for i, t in enumerate(tickers)}
    else:
        ohlcv = fetch_universe(tickers)
        if not ohlcv:
            raise RuntimeError("No price data could be fetched for any ticker in the universe.")
        benchmark = fetch_ohlcv(config.BENCHMARK_TICKER)["close"]
        fundamentals = fetch_fundamentals_universe(tickers)

    feature_matrix = build_feature_matrix(ohlcv, benchmark)

    if model is None:
        try:
            model = load_model()
        except FileNotFoundError:
            # No trained model on disk yet: fit one on this same universe so
            # the screener still produces a ranked list end-to-end.
            model = train_final_model(feature_matrix)

    latest = feature_matrix.sort_values("date").groupby("ticker").tail(1).copy()
    latest["surge_proba"] = predict_proba(model, latest)
    latest["health_score"] = latest["ticker"].map(lambda t: fundamentals.get(t, {}).get("health_score", 0.0))
    latest["per"] = latest["ticker"].map(lambda t: fundamentals.get(t, {}).get("per"))

    filtered = apply_discretionary_filters(latest, min_rs, min_health, min_proba)
    ranked = filtered.sort_values("surge_proba", ascending=False).head(top_n)

    cols = [
        "ticker", "date", "close", "surge_proba", "rs_rating", "health_score",
        "close_over_vwap20", "close_over_sma_5", "dist_to_bullish_ob",
        "n_active_bullish_ob", "volume_z", "per",
    ]
    return ranked[cols].reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Surge-candidate stock screener")
    parser.add_argument("--tickers", nargs="*", default=None, help="Space-separated tickers, e.g. 7203.T 6758.T")
    parser.add_argument("--tickers-file", type=str, default=None, help="Text file with one ticker per line")
    parser.add_argument("--min-rs", type=float, default=config.MIN_RS_RATING)
    parser.add_argument("--min-health", type=float, default=config.MIN_HEALTH_SCORE)
    parser.add_argument("--min-proba", type=float, default=config.MIN_SURGE_PROBA)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--out", type=str, default=None, help="Optional CSV output path")
    parser.add_argument("--demo", action="store_true", help="Use synthetic data instead of live Yahoo Finance fetch")
    args = parser.parse_args(argv)

    if args.tickers_file:
        tickers = [line.strip() for line in open(args.tickers_file) if line.strip()]
    elif args.tickers:
        tickers = args.tickers
    else:
        tickers = config.DEFAULT_UNIVERSE

    table = build_screening_table(
        tickers,
        min_rs=args.min_rs,
        min_health=args.min_health,
        min_proba=args.min_proba,
        top_n=args.top,
        demo=args.demo,
    )

    if table.empty:
        print("No candidates passed the filters.")
    else:
        with pd.option_context("display.max_columns", None, "display.width", 160):
            print(table.to_string(index=False))
        if args.out:
            table.to_csv(args.out, index=False)
            print(f"\nSaved to {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
