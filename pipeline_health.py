"""
pipeline_health.py — daily smoke test for the pocket-quant pipeline.

Usage:
  .venv/Scripts/python.exe pipeline_health.py
  # exits 0=GREEN, 1=YELLOW, 2=RED

As a module:
  from pipeline_health import check_pipeline_health
  result = check_pipeline_health()  # {status, checks, summary}
"""

import json
import os
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "output"
MODELS_DIR = Path(__file__).parent / "models"

_FRED_SERIES = ["GDP", "USEPUINDXD", "T10Y3M", "BAMLH0A0HYM2", "ICSA"]
_STATUS_RANK = {"GREEN": 0, "YELLOW": 1, "RED": 2}


def _worst(statuses: list[str]) -> str:
    return max(statuses, key=lambda s: _STATUS_RANK[s])


def _check_signals(asof_date: date) -> dict:
    path = OUTPUT_DIR / f"signals_{asof_date.isoformat()}.json"
    if not path.exists():
        return {"name": "signals_json", "status": "RED",
                "detail": f"Missing: {path.name}"}
    try:
        with open(path) as f:
            data = json.load(f)
        signals = data.get("signals", [])
        if not signals:
            return {"name": "signals_json", "status": "RED",
                    "detail": f"{path.name} exists but signals block is empty"}
        return {"name": "signals_json", "status": "GREEN",
                "detail": f"{len(signals)} signal(s) in {path.name}"}
    except Exception as exc:
        return {"name": "signals_json", "status": "RED",
                "detail": f"Parse error: {exc}"}


def _check_earnings_calendar() -> dict:
    path = OUTPUT_DIR / "earnings_calendar.json"
    if not path.exists():
        return {"name": "earnings_calendar", "status": "RED",
                "detail": "Missing earnings_calendar.json"}
    age_hours = (datetime.now().timestamp() - path.stat().st_mtime) / 3600
    if age_hours > 24:
        return {"name": "earnings_calendar", "status": "YELLOW",
                "detail": f"earnings_calendar.json is {age_hours:.1f}h old (>24h)"}
    try:
        with open(path) as f:
            data = json.load(f)
        n = len(data)
        if n < 10:
            return {"name": "earnings_calendar", "status": "YELLOW",
                    "detail": f"Only {n} tickers in earnings_calendar.json (expected >=10)"}
        return {"name": "earnings_calendar", "status": "GREEN",
                "detail": f"{n} tickers, age {age_hours:.1f}h"}
    except Exception as exc:
        return {"name": "earnings_calendar", "status": "RED",
                "detail": f"Parse error: {exc}"}


def _check_fred_caches() -> dict:
    max_age_days = 7
    missing = []
    stale = []
    ok = []
    for series in _FRED_SERIES:
        path = OUTPUT_DIR / f"fred_cache_{series}.parquet"
        if not path.exists():
            missing.append(series)
            continue
        age_days = (datetime.now().timestamp() - path.stat().st_mtime) / 86400
        if age_days > max_age_days:
            stale.append(f"{series} ({age_days:.1f}d)")
        else:
            ok.append(series)

    if missing:
        return {"name": "fred_caches", "status": "YELLOW",
                "detail": f"Missing FRED cache(s): {', '.join(missing)}"}
    if stale:
        return {"name": "fred_caches", "status": "YELLOW",
                "detail": f"Stale FRED cache(s): {', '.join(stale)}"}
    return {"name": "fred_caches", "status": "GREEN",
            "detail": f"All {len(_FRED_SERIES)} FRED series cached and fresh"}


def _check_ml_models() -> dict:
    if not MODELS_DIR.exists():
        return {"name": "ml_models", "status": "RED",
                "detail": "models/ directory missing"}

    model_files = list(MODELS_DIR.rglob("*.pkl")) + list(MODELS_DIR.rglob("*.keras"))
    if not model_files:
        return {"name": "ml_models", "status": "RED",
                "detail": "No model files found in models/"}

    ticker_dirs = [d for d in MODELS_DIR.iterdir() if d.is_dir()]
    count = len(ticker_dirs)

    oldest_mtime = min(f.stat().st_mtime for f in model_files)
    oldest_age_days = (datetime.now().timestamp() - oldest_mtime) / 86400

    if oldest_age_days > 7:
        return {"name": "ml_models", "status": "YELLOW",
                "detail": f"Oldest model is {oldest_age_days:.1f}d old (>7d); {count} tickers — ML is display-only, click Train Models to refresh"}
    return {"name": "ml_models", "status": "GREEN",
            "detail": f"{count} ticker model dirs; oldest {oldest_age_days:.1f}d old"}


def _check_train_log() -> dict:
    log_files = sorted(OUTPUT_DIR.glob("train_log_*.txt"))
    if not log_files:
        return {"name": "train_log", "status": "YELLOW",
                "detail": "No train_log_*.txt found in output/"}

    latest = log_files[-1]
    try:
        text = latest.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"name": "train_log", "status": "YELLOW",
                "detail": f"Could not read {latest.name}: {exc}"}

    lines = text.splitlines()
    error_lines = [l for l in lines if re.search(r'\bERROR\b', l)]
    if error_lines:
        return {"name": "train_log", "status": "YELLOW",
                "detail": f"{latest.name}: {len(error_lines)} ERROR line(s) found"}

    # Look for "Training complete — N succeeded" pattern
    last_line = lines[-1] if lines else ""
    m = re.search(r"(\d+) succeeded", last_line)
    if not m or int(m.group(1)) == 0:
        return {"name": "train_log", "status": "YELLOW",
                "detail": f"{latest.name}: no succeeded count in final line: {last_line[:120]}"}

    return {"name": "train_log", "status": "GREEN",
            "detail": f"{latest.name}: {m.group(1)} tickers succeeded, no ERRORs"}


def check_pipeline_health(asof_date: date | None = None) -> dict:
    """
    Run all pipeline health checks.

    Returns:
        {
            "status": "GREEN" | "YELLOW" | "RED",
            "checks": [{"name": str, "status": str, "detail": str}, ...],
            "summary": str,
        }
    """
    if asof_date is None:
        asof_date = date.today()

    checks = [
        _check_signals(asof_date),
        _check_earnings_calendar(),
        _check_fred_caches(),
        _check_ml_models(),
        _check_train_log(),
    ]

    overall = _worst([c["status"] for c in checks])
    failed = [c for c in checks if c["status"] != "GREEN"]
    if not failed:
        summary = "All checks GREEN"
    else:
        summary = "; ".join(f"{c['name']}={c['status']}: {c['detail']}" for c in failed)

    return {"status": overall, "checks": checks, "summary": summary}


if __name__ == "__main__":
    result = check_pipeline_health()
    status = result["status"]
    checks = result["checks"]

    print(f"Pipeline Health: {status}")
    print("-" * 50)
    for c in checks:
        indicator = "[OK]" if c["status"] == "GREEN" else f"[{c['status']}]"
        print(f"  {indicator:10s} {c['name']}: {c['detail']}")
    print("-" * 50)
    print(f"Summary: {result['summary']}")

    exit_code = {"GREEN": 0, "YELLOW": 1, "RED": 2}.get(status, 2)
    sys.exit(exit_code)
