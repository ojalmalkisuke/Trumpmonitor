"""
Flask web application for the TSE Early-Stage Reversal Scanner.

Routes:
  GET  /              – Main page with scan controls
  POST /api/scan/start – Start a scan (returns scan_id)
  GET  /api/scan/status/<scan_id> – Poll progress / results
  GET  /results/<scan_id> – View results page
  GET  /api/results/<scan_id> – Raw JSON results
"""

import json
import logging
import threading
import uuid
from datetime import datetime

from flask import Flask, jsonify, redirect, render_template, request, url_for

from config import SCAN_CONFIG
from scanner import run_scan, fetch_stock_data_batch, evaluate_stock
from stock_list import get_stock_list, get_fallback_stock_list
from demo_data import generate_demo_data, get_demo_stock_list

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# In-memory scan state (per scan_id)
# {scan_id: {"status": "running"|"complete"|"error", "progress": 0-100,
#            "done": int, "total": int, "candidates": [], "started_at": str,
#            "finished_at": str, "log": [str], "cfg": dict}}
_scans: dict[str, dict] = {}
_scans_lock = threading.Lock()


def _run_scan_bg(scan_id: str, tickers: list[str], cfg: dict, demo: bool = False):
    """Background thread worker for a scan job."""
    with _scans_lock:
        _scans[scan_id]["total"] = len(tickers)
        mode_label = "【デモ】" if demo else ""
        _scans[scan_id]["log"].append(f"{mode_label}{len(tickers)} 銘柄をスキャン開始...")

    def progress_cb(done: int, total: int, ticker: str, is_candidate: bool):
        pct = round(done / total * 100, 1) if total else 0
        with _scans_lock:
            _scans[scan_id]["done"] = done
            _scans[scan_id]["progress"] = pct
            if is_candidate:
                _scans[scan_id]["log"].append(f"✓ 候補: {ticker}")

    try:
        if demo:
            # Use synthetic data
            demo_data_map = generate_demo_data()
            total = len(tickers)
            candidates = []
            for i, ticker in enumerate(tickers):
                raw_df = demo_data_map.get(ticker)
                result = None
                try:
                    result = evaluate_stock(ticker, raw_df, cfg)
                except Exception as e:
                    logger.debug(f"Demo eval error {ticker}: {e}")
                if result:
                    candidates.append(result)
                progress_cb(i + 1, total, ticker, result is not None)
            candidates.sort(key=lambda x: x["score"], reverse=True)
        else:
            candidates = run_scan(tickers, cfg, progress_cb=progress_cb)

        with _scans_lock:
            _scans[scan_id]["status"] = "complete"
            _scans[scan_id]["progress"] = 100
            _scans[scan_id]["candidates"] = candidates
            _scans[scan_id]["finished_at"] = datetime.now().isoformat()
            _scans[scan_id]["log"].append(
                f"完了: {len(candidates)} 銘柄が条件を満たしました"
            )
    except Exception as e:
        logger.exception(f"Scan {scan_id} failed")
        with _scans_lock:
            _scans[scan_id]["status"] = "error"
            _scans[scan_id]["log"].append(f"エラー: {e}")


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    with _scans_lock:
        recent = sorted(
            [(sid, s) for sid, s in _scans.items()],
            key=lambda x: x[1].get("started_at", ""),
            reverse=True,
        )[:5]
    return render_template("index.html", recent_scans=recent, default_cfg=SCAN_CONFIG)


@app.route("/api/scan/start", methods=["POST"])
def start_scan():
    data = request.get_json(silent=True) or {}

    # Build config from request (with defaults)
    cfg = dict(SCAN_CONFIG)
    overrides = {
        "rsi_min":             ("rsi_min", float),
        "rsi_max":             ("rsi_max", float),
        "ma25_dev_min":        ("ma25_dev_min", float),
        "ma25_dev_max":        ("ma25_dev_max", float),
        "correction_min":      ("correction_min", float),
        "correction_max":      ("correction_max", float),
        "volume_spike_threshold": ("volume_spike_threshold", float),
        "min_price":           ("min_price", float),
        "min_avg_volume":      ("min_avg_volume", float),
        "fetch_workers":       ("fetch_workers", int),
    }
    for field, (key, cast) in overrides.items():
        if field in data:
            try:
                cfg[key] = cast(data[field])
            except (ValueError, TypeError):
                pass

    markets_raw = data.get("markets", "prime")
    markets = [m.strip() for m in markets_raw.split(",") if m.strip()]
    use_fallback = data.get("use_fallback", False)
    demo_mode = data.get("demo_mode", False)

    # Get stock list
    if demo_mode:
        tickers = get_demo_stock_list()
    else:
        try:
            if use_fallback:
                tickers = get_fallback_stock_list()
            else:
                tickers = get_stock_list(markets=markets)
        except Exception as e:
            return jsonify({"error": f"銘柄リスト取得エラー: {e}"}), 500

    if not tickers:
        return jsonify({"error": "銘柄リストが空です"}), 400

    # Limit for safety
    max_tickers = int(data.get("max_tickers", 0)) or len(tickers)
    tickers = tickers[:max_tickers]

    scan_id = uuid.uuid4().hex[:8]
    with _scans_lock:
        _scans[scan_id] = {
            "status": "running",
            "progress": 0,
            "done": 0,
            "total": len(tickers),
            "candidates": [],
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "log": [],
            "cfg": cfg,
            "markets": markets,
            "demo_mode": demo_mode,
        }

    thread = threading.Thread(
        target=_run_scan_bg, args=(scan_id, tickers, cfg, demo_mode), daemon=True
    )
    thread.start()

    return jsonify({"scan_id": scan_id, "total": len(tickers)})


@app.route("/api/scan/status/<scan_id>")
def scan_status(scan_id: str):
    with _scans_lock:
        state = _scans.get(scan_id)
    if state is None:
        return jsonify({"error": "Not found"}), 404

    # Don't include full candidates in status (use /api/results instead)
    return jsonify({
        "status":      state["status"],
        "progress":    state["progress"],
        "done":        state["done"],
        "total":       state["total"],
        "log":         state["log"][-20:],  # Last 20 log entries
        "count":       len(state["candidates"]),
        "started_at":  state["started_at"],
        "finished_at": state["finished_at"],
    })


@app.route("/api/results/<scan_id>")
def api_results(scan_id: str):
    with _scans_lock:
        state = _scans.get(scan_id)
    if state is None:
        return jsonify({"error": "Not found"}), 404
    return jsonify({
        "status":     state["status"],
        "candidates": state["candidates"],
        "count":      len(state["candidates"]),
        "scan_id":    scan_id,
        "started_at": state["started_at"],
        "finished_at":state["finished_at"],
    })


@app.route("/results/<scan_id>")
def results_page(scan_id: str):
    with _scans_lock:
        state = _scans.get(scan_id)
    if state is None:
        return "スキャン結果が見つかりません", 404
    return render_template(
        "results.html",
        scan_id=scan_id,
        state=state,
        candidates=state["candidates"],
    )


@app.route("/api/scans")
def list_scans():
    with _scans_lock:
        result = [
            {
                "scan_id":    sid,
                "status":     s["status"],
                "count":      len(s["candidates"]),
                "started_at": s["started_at"],
                "markets":    s.get("markets", []),
            }
            for sid, s in _scans.items()
        ]
    result.sort(key=lambda x: x["started_at"], reverse=True)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
