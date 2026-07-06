"""Central configuration for the surge-screening pipeline."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Default universe (Japanese large caps, Yahoo Finance tickers). Override via
# --tickers on the CLI or the Streamlit sidebar.
DEFAULT_UNIVERSE = [
    "7203.T",  # Toyota
    "6758.T",  # Sony
    "9984.T",  # SoftBank Group
    "8306.T",  # MUFG
    "6861.T",  # Keyence
    "9433.T",  # KDDI
    "4063.T",  # Shin-Etsu Chemical
    "6098.T",  # Recruit
    "8035.T",  # Tokyo Electron
    "9432.T",  # NTT
]
BENCHMARK_TICKER = "^N225"

# Label definition: does the stock rise more than SURGE_THRESHOLD within
# HORIZON_DAYS trading days?
HORIZON_DAYS = 3
SURGE_THRESHOLD = 0.07

# Feature engineering parameters
SMA_WINDOWS = (5, 25, 75)
EMA_WINDOWS = (12, 26)
RSI_PERIOD = 14
ATR_PERIOD = 14
BB_WINDOW = 20
BB_STD = 2.0
VOLUME_Z_WINDOW = 20
RS_RATING_WINDOW = 63  # ~1 quarter, IBD-style relative strength lookback
SWING_LOOKBACK = 3  # bars on each side to confirm a swing high/low (fractal)
FVG_MIN_GAP_PCT = 0.001  # ignore fair value gaps smaller than 0.1%

# Discretionary filter defaults
MIN_RS_RATING = 70
MIN_HEALTH_SCORE = 60
MIN_SURGE_PROBA = 0.5

# LightGBM defaults
LGBM_PARAMS = dict(
    objective="binary",
    metric="average_precision",
    boosting_type="gbdt",
    num_leaves=15,
    max_depth=4,
    learning_rate=0.05,
    n_estimators=300,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbosity=-1,
)
CV_SPLITS = 5
TOP_N_HIT = 5
