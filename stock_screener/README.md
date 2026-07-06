# 急騰候補スクリーナー (Surge Candidate Screener)

日本株（Yahoo Finance ティッカー、例: `7203.T`）を対象に、テクニカル指標・
SMC/Order Block系の需給フィーチャー・ファンダメンタルズ（EDB風スコア）を
組み合わせて「翌日/数日で急騰する確率」を LightGBM で予測し、裁量フィルター
（RS Rating・VWAP・Health Score）で絞り込んだ候補リストを出すツールです。

指示にあった6段階のアーキテクチャに沿ってモジュール化しています。

```
config.py          全パラメータ (ユニバース、閾値、モデルハイパーパラメータ)
data_loader.py      1) データ収集: OHLCV (yfinance) + ファンダメンタルズ + ローカルキャッシュ
features.py         2) 特徴量エンジニアリング: テクニカル指標 + RS Rating + SMC/OB/FVG/VP
model_trainer.py     3) MLモデル: LightGBM 二値分類 (急騰/非急騰), TimeSeriesSplit CV
screener.py          4) 裁量フィルター + スクリーニングCLI: EDB健全性・RS・VWAP
backtester.py        6) 検証: ウォークフォワード・バックテスト (エクイティカーブ, DD)
synthetic_data.py    ネットワークなしでパイプラインを試すための合成データ生成
app.py               Streamlit ダッシュボード (対話的スクリーニング + チャート)
tests/               pytest 単体テスト (合成データで特徴量・モデル・BTを検証)
```

「シナリオ分析」(先物手口・空売り比率・イベント) は、日本の先物手口データが
無料APIで取得できないため、`data_loader.fetch_fundamentals` に
`short_percent_of_float` / `short_ratio` (yfinance由来) のみ組み込んであります。
本格的な先物手口・投資部門別データを使う場合は、証券会社の有料APIやJPXデータを
`data_loader.py` に追加してください。

## セットアップ

```bash
cd stock_screener
pip install -r requirements.txt
```

## 使い方

### CLI スクリーナー

```bash
# デフォルトの日本株ユニバースでスクリーニング
python screener.py --top 10

# 独自ユニバース、CSV出力
python screener.py --tickers 7203.T 6758.T 9984.T --min-rs 80 --out result.csv

# ネットワーク接続なしで合成データを使って動作確認
python screener.py --demo --top 10
```

### Streamlit ダッシュボード

```bash
streamlit run app.py
```

サイドバーで「デモモード」にチェックを入れると、ネット接続なしで合成データ
による動作確認ができます（このリポジトリのサンドボックス環境は
Yahoo Financeへのアクセスがネットワークポリシーでブロックされているため、
実データでの検証は別環境で行ってください）。

### モデルの学習・検証

```python
from data_loader import fetch_universe, fetch_ohlcv
from features import build_feature_matrix
from model_trainer import time_series_cv, train_final_model, save_model
import config

ohlcv = fetch_universe(config.DEFAULT_UNIVERSE, period="3y")
benchmark = fetch_ohlcv(config.BENCHMARK_TICKER, period="3y")["close"]
matrix = build_feature_matrix(ohlcv, benchmark)

# 時系列CVで AUC / AP / AP lift / topN hit率 を確認
result_df, fold_metrics = time_series_cv(matrix)
print(fold_metrics)

# 本番用モデルを全期間で学習して保存
model = train_final_model(matrix)
save_model(model)  # models/surge_model.joblib に保存 -> screener.py が自動で読み込む
```

### ウォークフォワード・バックテスト

```python
from backtester import walk_forward_backtest
result = walk_forward_backtest(matrix, train_min_days=400, retrain_step_days=21, top_n=5)
print(result["summary"])  # win_rate, avg_return_per_trade, total_return, max_drawdown
```

## 実装済みの主な特徴量 (features.py)

- **テクニカル**: SMA(5/25/75)乖離率, RSI, MACD, ATR%, ボリンジャーバンド%b,
  ローリングVWAP乖離率, 出来高Zスコア, リターン(1日/5日)
- **RS Rating**: ベンチマーク(日経平均)対比の相対強度をユニバース内で
  1-99パーセンタイル化 (IBD流)
- **SMC / 逆問題OB**: フラクタルでスイング高値・安値を検出 →
  スイングを更新する強いインパルス(ATR基準)を検知 → その直前の逆行ローソク足を
  「Order Block」として逆算し、価格からの乖離率・アクティブ数を特徴量化
  (ミティゲーション/無効化ロジック込み)
- **FVG**: 3本足の価格ギャップ(Fair Value Gap)を検出し、最寄りゾーンまでの
  乖離率を特徴量化
- **Volume Profile POC**: ローリングウィンドウ内の出来高分布から
  Point of Control を近似計算し、現在値との乖離率を特徴量化

## 評価指標 (model_trainer.py)

- AUC, Average Precision (AP)
- **AP lift** = AP / ベースレート (ランダムに対する改善倍率)
- **Top-N hit率** = スコア上位N銘柄中、実際に急騰した割合

## 既知の制約 / 拡張ポイント

- ファンダメンタルズは yfinance の `info` から簡易的に計算した Health Score
  (ROE・利益率・売上成長率・負債比率の加重合成)。EDINET/決算データを使った
  より精緻なスコアに差し替え可能。
- 先物手口・空売り比率の時系列データ、イベントカレンダーは未実装
  (無料APIが存在しないため)。CSV/DBから読み込む関数を `data_loader.py` に
  追加して `features.py` の特徴量に合流させる形で拡張してください。
- バックテストは自前の軽量ウォークフォワード実装。約定コスト・スリッページは
  未反映。厳密な検証には vectorbt/backtrader への差し替えを推奨。
