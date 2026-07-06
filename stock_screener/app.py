"""Streamlit dashboard for interactive screening.

Run with:  streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from data_loader import fetch_universe, fetch_ohlcv, fetch_fundamentals_universe
from features import build_feature_matrix, detect_order_blocks, detect_fvg
from model_trainer import load_model, train_final_model, predict_proba
from screener import apply_discretionary_filters
from synthetic_data import generate_synthetic_universe, generate_synthetic_ohlcv

st.set_page_config(page_title="急騰候補スクリーナー", layout="wide")
st.title("急騰候補スクリーナー (Surge Candidate Screener)")

with st.sidebar:
    st.header("設定")
    tickers_text = st.text_area(
        "ティッカー (改行区切り, Yahoo Finance形式)",
        value="\n".join(config.DEFAULT_UNIVERSE),
        height=200,
    )
    min_rs = st.slider("最小 RS Rating", 1, 99, config.MIN_RS_RATING)
    min_health = st.slider("最小 Health Score", 0, 100, config.MIN_HEALTH_SCORE)
    min_proba = st.slider("最小 急騰確率", 0.0, 1.0, config.MIN_SURGE_PROBA, 0.05)
    top_n = st.number_input("表示件数", min_value=1, max_value=100, value=20)
    demo_mode = st.checkbox("デモモード (ネット接続なしで合成データを使用)", value=False)
    run_btn = st.button("スクリーニング実行", type="primary")

if run_btn:
    tickers = [t.strip() for t in tickers_text.splitlines() if t.strip()]
    with st.spinner("データ取得・特徴量計算中..."):
        try:
            if demo_mode:
                ohlcv = generate_synthetic_universe(tickers, n_days=500)
                benchmark = generate_synthetic_ohlcv(n_days=500, seed=999)["close"]
            else:
                ohlcv = fetch_universe(tickers)
                benchmark = fetch_ohlcv(config.BENCHMARK_TICKER)["close"]
            feature_matrix = build_feature_matrix(ohlcv, benchmark)
            try:
                model = load_model()
            except FileNotFoundError:
                model = train_final_model(feature_matrix)
                st.info("学習済みモデルが無いため、このユニバースで簡易学習しました。")

            latest = feature_matrix.sort_values("date").groupby("ticker").tail(1).copy()
            latest["surge_proba"] = predict_proba(model, latest)
            if demo_mode:
                fundamentals = {t: {"health_score": 50.0 + 10 * (i % 5), "per": 15.0} for i, t in enumerate(latest["ticker"])}
            else:
                fundamentals = fetch_fundamentals_universe(list(latest["ticker"]))
            latest["health_score"] = latest["ticker"].map(lambda t: fundamentals.get(t, {}).get("health_score", 0.0))
            latest["per"] = latest["ticker"].map(lambda t: fundamentals.get(t, {}).get("per"))

            st.session_state["ohlcv"] = ohlcv
            st.session_state["latest"] = latest
        except Exception as exc:
            st.error(f"データ取得に失敗しました: {exc}")
            st.stop()

if "latest" in st.session_state:
    latest = st.session_state["latest"]
    filtered = apply_discretionary_filters(latest, min_rs, min_health, min_proba)
    ranked = filtered.sort_values("surge_proba", ascending=False).head(top_n)

    st.subheader(f"候補銘柄 ({len(ranked)}件)")
    display_cols = [
        "ticker", "close", "surge_proba", "rs_rating", "health_score",
        "close_over_vwap20", "dist_to_bullish_ob", "n_active_bullish_ob", "volume_z", "per",
    ]
    st.dataframe(ranked[display_cols].reset_index(drop=True), use_container_width=True)

    st.subheader("チャート & Order Block ゾーン")
    chart_ticker = st.selectbox("銘柄選択", options=list(latest["ticker"]))
    if chart_ticker and chart_ticker in st.session_state["ohlcv"]:
        raw = st.session_state["ohlcv"][chart_ticker].tail(150)
        annotated = detect_fvg(detect_order_blocks(raw))

        fig = go.Figure(data=[go.Candlestick(
            x=annotated.index, open=annotated["open"], high=annotated["high"],
            low=annotated["low"], close=annotated["close"], name=chart_ticker,
        )])
        fig.update_layout(height=500, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("左のサイドバーでティッカーを設定し、「スクリーニング実行」を押してください。")
