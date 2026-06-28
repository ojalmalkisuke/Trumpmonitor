"""
Fetch and cache TSE (Tokyo Stock Exchange) stock lists.

Primary source: JPX official Excel download
Fallback: Curated list of ~300 major TSE stocks
"""
import io
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

CACHE_DIR = Path(os.path.dirname(__file__)) / ".cache"
CACHE_FILE = CACHE_DIR / "stock_list.json"
CACHE_MAX_AGE_DAYS = 7

# JPX publishes the full listed stock list as Excel (updated on business days)
JPX_LIST_URL = (
    "https://www.jpx.co.jp/markets/statistics-equities/misc/"
    "tvdivq0000001vg2-att/data_j.xls"
)

# Market segment name mapping (Japanese → internal key)
MARKET_MAP = {
    "prime":    ["プライム", "Prime"],
    "standard": ["スタンダード", "Standard"],
    "growth":   ["グロース", "Growth"],
}

# Curated list of major TSE stocks for fallback (~300 codes)
_FALLBACK_CODES = [
    # Electronics / Tech
    6758, 6752, 6701, 6702, 6503, 6501, 6861, 6857, 6954, 6902,
    6971, 6976, 6981, 4063, 8035, 6723, 6724, 6645, 6770, 6781,
    # Semiconductor equipment
    6594, 6479, 6471, 6473, 6383, 6412,
    # Automotive
    7203, 7267, 7269, 7270, 7201, 7202, 7205, 7211, 7272,
    # Finance / Banking
    8306, 8316, 8411, 8604, 8630, 8766, 8750, 8591, 8253, 8267,
    8795, 8725,
    # Trading companies
    8001, 8002, 8003, 8031, 8053, 8058,
    # Retail
    3382, 8267, 3086, 3099,
    # Real Estate
    3289, 8801, 8802, 8830, 3003, 3231,
    # Materials / Steel
    5401, 5411, 5713, 5801, 5802, 5803, 4183, 4188, 5020,
    5108, 5201, 5202,
    # Healthcare / Pharma
    4502, 4503, 4506, 4507, 4519, 4523, 4543, 4568, 4578,
    # Construction
    1801, 1802, 1803, 1808, 1812, 1925, 1928,
    # Telecom
    9432, 9433, 9434, 9984,
    # Transportation
    9001, 9005, 9007, 9008, 9009, 9020, 9021, 9022, 9024,
    9062, 9064, 9104, 9107, 9202, 9301,
    # Energy / Utilities
    9501, 9502, 9503, 9531, 9532, 1605,
    # Food / Beverage
    2002, 2282, 2502, 2503, 2897, 4901, 4902,
    # Machinery
    6301, 6302, 6305, 6326, 6361, 6367,
    6103, 7731, 7733, 7735, 7741, 7751, 7752, 7762,
    # IT / Services
    4307, 4661, 4689, 4704, 4751, 4755, 9613, 9735, 2413, 2432,
    # Conglomerate / Other
    9983, 7974, 7832, 7951, 4452, 7011, 7012, 7013,
    7911, 7912, 9602, 6098, 6370,
    7003, 7004, 9301, 1301, 1332, 1333, 1721, 3407,
    # Mid-cap growth
    4385, 4387, 4519, 3436, 4062, 4101, 4205, 4206, 4208,
    5631, 5703, 5707, 5711, 5714, 5715, 5726, 5727, 5819, 5820,
    6006, 6113, 6146,
]


def download_jpx_list() -> pd.DataFrame | None:
    """Download TSE stock list Excel from JPX website."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(JPX_LIST_URL, headers=headers, timeout=30)
        resp.raise_for_status()
        return pd.read_excel(io.BytesIO(resp.content), engine="xlrd")
    except Exception as e:
        logger.warning(f"JPX download failed: {e}")
        return None


def parse_jpx_df(df: pd.DataFrame, markets: list[str]) -> list[str]:
    """Extract ticker symbols from the JPX Excel dataframe."""
    # Identify columns
    code_col = market_col = None
    for col in df.columns:
        s = str(col)
        if "コード" in s or s.lower() == "code":
            code_col = col
        if "市場" in s or "区分" in s:
            market_col = col

    if code_col is None and len(df.columns) > 0:
        code_col = df.columns[0]

    allowed_segments: set[str] = set()
    if markets != ["all"] and market_col:
        for m in markets:
            for seg in MARKET_MAP.get(m.lower(), []):
                allowed_segments.add(seg)

    tickers = []
    for _, row in df.iterrows():
        code = str(row[code_col]).strip().split(".")[0]
        if not (code.isdigit() and len(code) == 4):
            continue
        if allowed_segments and market_col:
            market_str = str(row.get(market_col, ""))
            if not any(seg in market_str for seg in allowed_segments):
                continue
        tickers.append(f"{code}.T")

    return tickers


def get_fallback_stock_list() -> list[str]:
    """Return the hardcoded curated fallback list."""
    return [f"{c}.T" for c in sorted(set(_FALLBACK_CODES))]


def get_stock_list(
    markets: list[str] | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> list[str]:
    """
    Return TSE stock ticker list (format: '7203.T').

    Priority:
    1. Cache (if fresh and not force_refresh)
    2. JPX website download
    3. Hardcoded fallback list
    """
    if markets is None:
        markets = ["prime"]

    CACHE_DIR.mkdir(exist_ok=True)

    # 1. Try cache
    if use_cache and not force_refresh and CACHE_FILE.exists():
        try:
            with open(CACHE_FILE) as f:
                cache = json.load(f)
            age = datetime.now() - datetime.fromisoformat(cache["date"])
            if age < timedelta(days=CACHE_MAX_AGE_DAYS):
                logger.info(f"Using cached stock list ({cache.get('count', '?')} stocks)")
                return cache["stocks"]
        except Exception:
            pass

    # 2. Download from JPX
    df = download_jpx_list()
    if df is not None:
        stocks = parse_jpx_df(df, markets)
        if stocks:
            with open(CACHE_FILE, "w") as f:
                json.dump({
                    "date": datetime.now().isoformat(),
                    "stocks": stocks,
                    "count": len(stocks),
                    "markets": markets,
                }, f, ensure_ascii=False)
            logger.info(f"Downloaded {len(stocks)} stocks from JPX ({', '.join(markets)})")
            return stocks

    # 3. Fallback
    logger.warning("Using fallback stock list (JPX download unavailable)")
    return get_fallback_stock_list()
