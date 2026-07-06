"""Lightweight walk-forward backtest: retrain the model on an expanding
window, score the next block of dates, take the top-N ranked tickers each
day, and track the realized forward return. No external backtest engine
(backtrader/vectorbt) is required — this keeps the dependency footprint
small while covering the walk-forward + drawdown checks the spec asks for.
Swap in vectorbt/backtrader later if you need intraday fills, slippage
models, or order-book simulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import FEATURE_COLUMNS
from model_trainer import train_final_model, predict_proba, evaluate


def add_forward_return(feature_matrix: pd.DataFrame, horizon: int = config.HORIZON_DAYS) -> pd.DataFrame:
    """Simple (non-max) forward return per ticker, used for realistic P&L —
    distinct from the max-based `label` used for training."""
    out = feature_matrix.copy()
    out["forward_return"] = (
        out.groupby("ticker")["close"].shift(-horizon) / out["close"] - 1
    )
    return out


def walk_forward_backtest(
    feature_matrix: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    horizon: int = config.HORIZON_DAYS,
    top_n: int = config.TOP_N_HIT,
    min_proba: float = config.MIN_SURGE_PROBA,
    train_min_days: int = 252,
    retrain_step_days: int = 21,
) -> dict:
    df = add_forward_return(feature_matrix, horizon)
    df = df.dropna(subset=["label"]).sort_values("date")
    dates = sorted(df["date"].unique())
    if len(dates) <= train_min_days:
        raise ValueError("Not enough history for the requested train_min_days")

    picks = []
    fold_metrics = []
    start = train_min_days
    while start < len(dates):
        end = min(start + retrain_step_days, len(dates))
        train_cutoff = dates[start]
        train_df = df[df["date"] < train_cutoff]
        test_df = df[(df["date"] >= dates[start]) & (df["date"] <= dates[end - 1])]

        if train_df["label"].nunique() < 2 or test_df.empty:
            start = end
            continue

        model = train_final_model(train_df, feature_columns)
        scores = predict_proba(model, test_df, feature_columns)
        test_df = test_df.assign(score=scores)

        m = evaluate(test_df["label"].values, test_df["score"].values)
        m["fold_start"] = dates[start]
        m["fold_end"] = dates[end - 1]
        m["n_train"] = len(train_df)
        m["n_test"] = len(test_df)
        fold_metrics.append(m)

        for date, day_df in test_df.groupby("date"):
            selected = day_df[day_df["score"] >= min_proba].nlargest(top_n, "score")
            picks.append(selected[["date", "ticker", "score", "forward_return", "label"]])

        start = end

    picks_df = pd.concat(picks, axis=0, ignore_index=True) if picks else pd.DataFrame(
        columns=["date", "ticker", "score", "forward_return", "label"]
    )

    daily_return = picks_df.groupby("date")["forward_return"].mean() if not picks_df.empty else pd.Series(dtype=float)
    equity_curve = (1 + daily_return.fillna(0)).cumprod()
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1

    summary = {
        "n_trades": len(picks_df),
        "win_rate": float((picks_df["forward_return"] > 0).mean()) if not picks_df.empty else float("nan"),
        "avg_return_per_trade": float(picks_df["forward_return"].mean()) if not picks_df.empty else float("nan"),
        "hit_rate_label": float(picks_df["label"].mean()) if not picks_df.empty else float("nan"),
        "total_return": float(equity_curve.iloc[-1] - 1) if len(equity_curve) else float("nan"),
        "max_drawdown": float(drawdown.min()) if len(drawdown) else float("nan"),
    }

    return {
        "picks": picks_df,
        "equity_curve": equity_curve,
        "drawdown": drawdown,
        "fold_metrics": pd.DataFrame(fold_metrics),
        "summary": summary,
    }
