import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from features import build_feature_matrix, FEATURE_COLUMNS
from synthetic_data import generate_synthetic_universe, generate_synthetic_ohlcv
from model_trainer import time_series_cv, train_final_model, predict_proba, evaluate, top_n_hit_rate, ap_lift
from backtester import walk_forward_backtest


def _sample_matrix(n_tickers=6, n_days=600):
    tickers = [f"T{i}" for i in range(n_tickers)]
    universe = generate_synthetic_universe(tickers, n_days=n_days, surge_prob=0.03, surge_size=0.12)
    benchmark = generate_synthetic_ohlcv(n_days=n_days, seed=999)["close"]
    return build_feature_matrix(universe, benchmark)


def test_metrics_sane_bounds():
    y_true = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9, 0.6, 0.4, 0.05, 0.15, 0.7])
    m = evaluate(y_true, y_score, top_n=3)
    assert 0 <= m["auc"] <= 1
    assert 0 <= m["ap"] <= 1
    assert m["ap_lift"] >= 0
    assert 0 <= m["top_n_hit_rate"] <= 1
    assert top_n_hit_rate(y_true, y_score, n=3) == 1.0  # top-3 scores are all true positives here


def test_time_series_cv_runs_without_lookahead_errors():
    matrix = _sample_matrix()
    result_df, fold_metrics = time_series_cv(matrix, n_splits=3)
    assert "oof_score" in result_df.columns
    assert len(fold_metrics) == 3
    for m in fold_metrics:
        assert m["n_train"] > 0 and m["n_test"] > 0


def test_train_final_model_and_predict():
    matrix = _sample_matrix()
    model = train_final_model(matrix)
    scores = predict_proba(model, matrix.dropna(subset=["label"]))
    assert scores.between(0, 1).all()


def test_walk_forward_backtest_produces_summary():
    matrix = _sample_matrix(n_tickers=8, n_days=700)
    result = walk_forward_backtest(matrix, train_min_days=300, retrain_step_days=30, top_n=3, min_proba=0.0)
    assert "summary" in result
    assert "max_drawdown" in result["summary"]
    assert result["summary"]["max_drawdown"] <= 0 or np.isnan(result["summary"]["max_drawdown"])
