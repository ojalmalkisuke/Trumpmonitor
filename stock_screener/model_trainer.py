"""Trains and evaluates the LightGBM surge classifier, and provides the
walk-forward-friendly metrics the strategy cares about: AUC, Average
Precision, AP lift (vs. base rate), and top-N hit rate.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

import config
from features import FEATURE_COLUMNS


def top_n_hit_rate(y_true: np.ndarray, y_score: np.ndarray, n: int = config.TOP_N_HIT) -> float:
    """Fraction of the top-N highest-scored samples that were true positives."""
    if len(y_true) == 0:
        return float("nan")
    n = min(n, len(y_true))
    top_idx = np.argsort(y_score)[::-1][:n]
    return float(np.mean(np.asarray(y_true)[top_idx]))


def ap_lift(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision divided by the base (prevalence) rate — how many
    times better than random the ranking is."""
    base_rate = np.mean(y_true)
    if base_rate == 0:
        return float("nan")
    return average_precision_score(y_true, y_score) / base_rate


def evaluate(y_true: np.ndarray, y_score: np.ndarray, top_n: int = config.TOP_N_HIT) -> dict:
    if len(np.unique(y_true)) < 2:
        return {"auc": float("nan"), "ap": float("nan"), "ap_lift": float("nan"),
                "top_n_hit_rate": top_n_hit_rate(y_true, y_score, top_n), "base_rate": float(np.mean(y_true))}
    return {
        "auc": roc_auc_score(y_true, y_score),
        "ap": average_precision_score(y_true, y_score),
        "ap_lift": ap_lift(y_true, y_score),
        "top_n_hit_rate": top_n_hit_rate(y_true, y_score, top_n),
        "base_rate": float(np.mean(y_true)),
    }


def _prepare_xy(feature_matrix: pd.DataFrame, feature_columns: list[str] = FEATURE_COLUMNS):
    df = feature_matrix.dropna(subset=["label"]).copy()
    df = df.sort_values("date")
    X = df[feature_columns]
    y = df["label"].astype(int)
    return df, X, y


def time_series_cv(
    feature_matrix: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    n_splits: int = config.CV_SPLITS,
    params: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Chronological cross-validation (no shuffling, no look-ahead). Returns
    the input frame with an added `oof_score` column plus per-fold metrics."""
    df, X, y = _prepare_xy(feature_matrix, feature_columns)
    params = {**config.LGBM_PARAMS, **(params or {})}

    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof = np.full(len(df), np.nan)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        model = LGBMClassifier(**params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        oof[test_idx] = scores
        m = evaluate(y.iloc[test_idx].values, scores)
        m["fold"] = fold
        m["n_train"] = len(train_idx)
        m["n_test"] = len(test_idx)
        fold_metrics.append(m)

    df = df.copy()
    df["oof_score"] = oof
    return df, fold_metrics


def train_final_model(
    feature_matrix: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    params: dict | None = None,
) -> LGBMClassifier:
    _, X, y = _prepare_xy(feature_matrix, feature_columns)
    params = {**config.LGBM_PARAMS, **(params or {})}
    model = LGBMClassifier(**params)
    model.fit(X, y)
    return model


def save_model(model: LGBMClassifier, path=None):
    path = path or (config.MODEL_DIR / "surge_model.joblib")
    joblib.dump(model, path)
    return path


def load_model(path=None) -> LGBMClassifier:
    path = path or (config.MODEL_DIR / "surge_model.joblib")
    return joblib.load(path)


def predict_proba(model: LGBMClassifier, feature_matrix: pd.DataFrame, feature_columns: list[str] = FEATURE_COLUMNS) -> pd.Series:
    # LightGBM natively handles NaNs as "missing" both at train and predict
    # time, so features are passed through unmodified for consistency.
    X = feature_matrix[feature_columns]
    return pd.Series(model.predict_proba(X)[:, 1], index=feature_matrix.index)
