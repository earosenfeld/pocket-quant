"""exp_v12_banded_basket — Multi-ETF VIX-banded basket search.

Baseline: V7 default (94f4559d): TQQQ sleeve=0.55, vix_max=18, decay=3bps/day, 30yr CAGR 36.1%.

Hypothesis:
  Different leverage levels may be optimal at different VIX regimes. Instead of a single
  ETF/sleeve firing for all VIX < 18, route to the right ETF per VIX band:
    Band 1 (deep calm, VIX < band1_vix_max): max-leverage ETF (TQQQ/UPRO)
    Band 2 (mild calm, band1 <= VIX < band2_vix_max): mid-leverage (UPRO/QLD/SSO)
    Band 3 (transitional, band2 <= VIX < band3_vix_max): conservative leverage (SSO/QLD)
    VIX >= band3_vix_max: pure cash buffer (existing behavior, unchanged)

Back-compat: leveraged_etf_banded_enabled=False reproduces V7 single-ticker exactly.

Search grid (~200 sampled from):
  band1_ticker     in ["TQQQ", "UPRO"]
  band1_vix_max    in [10.0, 12.0, 14.0]
  band1_sleeve     in [0.50, 0.55, 0.60, 0.65]
  band2_ticker     in ["UPRO", "QLD", "SSO"]
  band2_vix_max    in [14.0, 15.0, 16.0]
  band2_sleeve     in [0.45, 0.50, 0.55]
  band3_ticker     in ["SSO", "QLD"]
  band3_vix_max    in [17.0, 18.0, 20.0]
  band3_sleeve     in [0.40, 0.45, 0.50]

Total grid: 2×3×4×3×3×3×2×3×3 = 11,664 cells. Sample 200 with random seed.

Reliability gates (same as v11, all 4 windows must pass):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

sleeve_pct cap: 0.65 max per band to keep V5 signal backbone active.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from strategy_backtest import BacktestConfig, run_strategy_backtest  # noqa: E402

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp_v12")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v12_banded_basket_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v12_banded_basket_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v11)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# ── Universe (same as v5/v9/v10/v11) ──────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V7 default (94f4559d) backbone — all V5/V6/V7 params baked in ─────────────
BASELINE = {
    "cash_buffer_band_low":  -0.5,
    "cash_buffer_band_mid":  0.0,
    "cash_buffer_band_high": 0.5,
    "inst_threshold":        0.04,
    "position_size_pct":     0.08,
    "position_sizing_mode":  "flat",
    "kelly_fraction":        0.2,
    # V5 trend override
    "trend_override_spy_ma_pct":   0.05,
    "trend_override_vix_max":      16.0,
    "trend_override_relaxed_inst": 0.005,
    # V5 per-ticker momentum
    "per_ticker_momentum_ma_window":    100,
    "per_ticker_momentum_pct":          0.08,
    "per_ticker_momentum_relaxed_inst": 0.005,
    # V7 single-ticker defaults (active when banded=False for back-compat check)
    "leveraged_etf_ticker":        "TQQQ",
    "leveraged_etf_vix_max":       18.0,
    "leveraged_etf_sleeve_pct":    0.55,
    "leveraged_etf_decay_bps":     3.0,
}

# ── Search space ───────────────────────────────────────────────────────────────
SEARCH_SPACE = {
    "band1_ticker":  ["TQQQ", "UPRO"],
    "band1_vix_max": [10.0, 12.0, 14.0],
    "band1_sleeve":  [0.50, 0.55, 0.60, 0.65],
    "band2_ticker":  ["UPRO", "QLD", "SSO"],
    "band2_vix_max": [14.0, 15.0, 16.0],
    "band2_sleeve":  [0.45, 0.50, 0.55],
    "band3_ticker":  ["SSO", "QLD"],
    "band3_vix_max": [17.0, 18.0, 20.0],
    "band3_sleeve":  [0.40, 0.45, 0.50],
}

MAX_ATTEMPTS = 200


def _all_cells() -> list[dict]:
    keys = list(SEARCH_SPACE.keys())
    vals = [SEARCH_SPACE[k] for k in keys]
    cells = []
    for combo in itertools.product(*vals):
        cell = dict(zip(keys, combo))
        # Skip cells where band vix_max levels don't increase monotonically
        if cell["band1_vix_max"] >= cell["band2_vix_max"]:
            continue
        if cell["band2_vix_max"] >= cell["band3_vix_max"]:
            continue
        cells.append(cell)
    return cells


def _config_hash(params: dict) -> str:
    s = json.dumps(params, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _make_backtest_config(params: dict, window: str, label: str) -> BacktestConfig:
    start, end = WINDOWS[window]
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        # Cash buffer — V4 graduated mode with V5 baseline bands
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=float(BASELINE["cash_buffer_band_low"]),
        cash_buffer_band_mid=float(BASELINE["cash_buffer_band_mid"]),
        cash_buffer_band_high=float(BASELINE["cash_buffer_band_high"]),
        # Signal gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=float(BASELINE["inst_threshold"]),
        enable_recovery_mode=True,
        # Position sizing
        position_size_pct=float(BASELINE["position_size_pct"]),
        position_sizing_mode=str(BASELINE["position_sizing_mode"]),
        sizing_kelly_multiplier=float(BASELINE["kelly_fraction"]),
        # Costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        # V5 trend override
        trend_override_enabled=True,
        trend_override_spy_ma_pct=float(BASELINE["trend_override_spy_ma_pct"]),
        trend_override_vix_max=float(BASELINE["trend_override_vix_max"]),
        trend_override_relaxed_inst=float(BASELINE["trend_override_relaxed_inst"]),
        # V5 per-ticker momentum override
        per_ticker_momentum_override_enabled=True,
        per_ticker_momentum_ma_window=int(BASELINE["per_ticker_momentum_ma_window"]),
        per_ticker_momentum_pct=float(BASELINE["per_ticker_momentum_pct"]),
        per_ticker_momentum_relaxed_inst=float(BASELINE["per_ticker_momentum_relaxed_inst"]),
        # V7 single-ticker sleeve (still active alongside banded, but banded takes precedence when enabled)
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BASELINE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BASELINE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BASELINE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BASELINE["leveraged_etf_decay_bps"]),
        # V12 banded basket (search params)
        leveraged_etf_banded_enabled=True,
        leveraged_etf_band1_ticker=str(params["band1_ticker"]),
        leveraged_etf_band1_vix_max=float(params["band1_vix_max"]),
        leveraged_etf_band1_sleeve=float(params["band1_sleeve"]),
        leveraged_etf_band2_ticker=str(params["band2_ticker"]),
        leveraged_etf_band2_vix_max=float(params["band2_vix_max"]),
        leveraged_etf_band2_sleeve=float(params["band2_sleeve"]),
        leveraged_etf_band3_ticker=str(params["band3_ticker"]),
        leveraged_etf_band3_vix_max=float(params["band3_vix_max"]),
        leveraged_etf_band3_sleeve=float(params["band3_sleeve"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v12_{h}_{window}"
    try:
        cfg = _make_backtest_config(params, window, label)
        result = run_strategy_backtest(cfg)
        m = result.metrics
        return {
            "sharpe":       float(m.get("sharpe", 0.0)),
            "cagr":         float(m.get("cagr", 0.0)),
            "max_drawdown": float(m.get("max_drawdown", 0.0)),
        }
    except Exception as e:
        log.warning("  ERROR %s %s: %s", h, window, e)
        traceback.print_exc()
        return None


def _load_frontier() -> dict:
    if FRONTIER_FILE.exists():
        try:
            return json.loads(FRONTIER_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"survivors": [], "meta": {
        "W6_kill_threshold":       KILL_W6_SHARPE,
        "W3_kill_threshold":       KILL_W3_SHARPE,
        "precovid_kill_threshold": KILL_PRECOVID_SHARPE,
        "30yr_cagr_min":           KILL_30YR_CAGR,
        "30yr_maxdd_min":          KILL_30YR_MAXDD,
        "baseline_hash":           "94f4559d",
        "note": (
            "v12: multi-ETF VIX-banded basket. "
            "Band1 (VIX<band1_vix_max): TQQQ/UPRO at high sleeve. "
            "Band2 (band1<=VIX<band2_vix_max): UPRO/QLD/SSO at mid sleeve. "
            "Band3 (band2<=VIX<band3_vix_max): SSO/QLD at conservative sleeve. "
            "VIX>=band3_vix_max: existing graduated cash buffer. "
            "sleeve cap 0.65 to keep 13F signal backbone active."
        ),
    }}


def _save_frontier(frontier: dict) -> None:
    FRONTIER_FILE.write_text(json.dumps(frontier, indent=2), encoding="utf-8")


def _log_attempt(record: dict) -> None:
    with ATTEMPTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _git_commit_push(msg: str) -> None:
    try:
        subprocess.run(
            ["git", "add",
             "output/exp_v12_banded_basket_frontier.json",
             "output/exp_v12_banded_basket_attempts.jsonl"],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", msg],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "push"],
            cwd=ROOT, check=True, capture_output=True, timeout=60
        )
        log.info("  git push ok: %s", msg)
    except Exception as e:
        log.warning("  git error: %s", e)


def _update_agent_notes(attempts: int, survivors: int, top_cagr: float) -> None:
    entry = (
        f"\n## exp_v12_banded_basket progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_cagr={top_cagr*100:.2f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"baseline: 94f4559d (V7 TQQQ 0.55/18/3bps, 30yr CAGR 36.1%)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v12_banded_basket starting ===")
    log.info("Baseline: 94f4559d (V7 TQQQ sleeve=0.55, vix_max=18, decay=3bps) -> 30yr CAGR 36.1%%")
    log.info("Kill thresholds: W6>=%.2f W3>=%.2f pre_covid>=%.2f 30yr_cagr>=%.1f%% 30yr_maxdd>=%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)

    all_cells = _all_cells()
    log.info("Grid: %d valid cells (after monotonicity filter)", len(all_cells))

    frontier = _load_frontier()
    survivors = frontier["survivors"]
    n_survivors = len(survivors)

    # Count existing attempts + build seen set
    n_attempts = 0
    seen_hashes: set[str] = set()
    if ATTEMPTS_FILE.exists():
        for line in ATTEMPTS_FILE.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                n_attempts += 1
                seen_hashes.add(rec.get("hash", ""))
            except Exception:
                pass

    log.info("Resuming: %d attempts so far, %d survivors", n_attempts, n_survivors)

    COMMIT_EVERY  = 10
    NOTES_EVERY   = 20
    MAX_SURVIVORS = 200

    top_cagr = max((s["30yr"]["cagr"] for s in survivors), default=0.0)

    random.seed(42 + n_attempts)
    random.shuffle(all_cells)

    for params in all_cells:
        if n_attempts >= MAX_ATTEMPTS or n_survivors >= MAX_SURVIVORS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        attempt_rec = {
            "attempt": n_attempts,
            "hash":    h,
            "params":  params,
            "ts":      datetime.now().isoformat(),
            "outcome": "pending",
            "windows": {},
        }

        log.info("[%d/%d] testing %s: b1=%s/%.0f/%.2f b2=%s/%.0f/%.2f b3=%s/%.0f/%.2f",
                 n_attempts, MAX_ATTEMPTS, h,
                 params["band1_ticker"], params["band1_vix_max"], params["band1_sleeve"],
                 params["band2_ticker"], params["band2_vix_max"], params["band2_sleeve"],
                 params["band3_ticker"], params["band3_vix_max"], params["band3_sleeve"])

        # Gate 1: W6
        w6 = _run_window(params, "W6", h)
        if w6 is None:
            attempt_rec["outcome"] = "error_W6"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W6"] = w6
        if w6["sharpe"] < KILL_W6_SHARPE:
            log.info("  KILL W6 Sharpe=%.2f < %.2f", w6["sharpe"], KILL_W6_SHARPE)
            attempt_rec["outcome"] = "killed_W6"
            attempt_rec["reliability_gate"] = f"FAIL W6 sharpe={w6['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_v12 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            if n_attempts % NOTES_EVERY == 0:
                _update_agent_notes(n_attempts, n_survivors, top_cagr)
            continue

        # Gate 2: W3
        w3 = _run_window(params, "W3", h)
        if w3 is None:
            attempt_rec["outcome"] = "error_W3"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W3"] = w3
        if w3["sharpe"] < KILL_W3_SHARPE:
            log.info("  KILL W3 Sharpe=%.2f < %.2f", w3["sharpe"], KILL_W3_SHARPE)
            attempt_rec["outcome"] = "killed_W3"
            attempt_rec["reliability_gate"] = f"FAIL W3 sharpe={w3['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_v12 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            continue

        # Gate 3: pre_covid
        pc = _run_window(params, "pre_covid", h)
        if pc is None:
            attempt_rec["outcome"] = "error_precovid"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["pre_covid"] = pc
        if pc["sharpe"] < KILL_PRECOVID_SHARPE:
            log.info("  KILL pre_covid Sharpe=%.2f < %.2f", pc["sharpe"], KILL_PRECOVID_SHARPE)
            attempt_rec["outcome"] = "killed_precovid"
            attempt_rec["reliability_gate"] = f"FAIL pre_covid sharpe={pc['sharpe']:.2f}"
            _log_attempt(attempt_rec)
            continue

        # Gate 4: 30yr (most expensive — only run if all prior pass)
        y30 = _run_window(params, "30yr", h)
        if y30 is None:
            attempt_rec["outcome"] = "error_30yr"
            attempt_rec["reliability_gate"] = "ERROR"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["30yr"] = y30
        cagr_ok = y30["cagr"] >= KILL_30YR_CAGR
        dd_ok   = y30["max_drawdown"] >= KILL_30YR_MAXDD
        if not (cagr_ok and dd_ok):
            log.info("  KILL 30yr CAGR=%.2f%% (need >=%.1f%%) MaxDD=%.1f%% (need >=%.0f%%)",
                     y30["cagr"] * 100, KILL_30YR_CAGR * 100,
                     y30["max_drawdown"] * 100, KILL_30YR_MAXDD * 100)
            attempt_rec["outcome"] = "killed_30yr"
            attempt_rec["reliability_gate"] = (
                f"FAIL 30yr cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            )
            _log_attempt(attempt_rec)
            continue

        # ── SURVIVOR ──────────────────────────────────────────────────────────
        n_survivors += 1
        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
        )

        survivor = {
            "rank":      n_survivors,
            "hash":      h,
            "params":    params,
            "W6":        w6,
            "W3":        w3,
            "pre_covid": pc,
            "30yr":      y30,
            "attempt":   n_attempts,
            "ts":        datetime.now().isoformat(),
        }
        survivors.append(survivor)
        frontier["survivors"] = survivors
        _save_frontier(frontier)
        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]

        log.info("  SURVIVOR #%d hash=%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_v12 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"b1={params['band1_ticker']} b2={params['band2_ticker']} b3={params['band3_ticker']}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr)

        if n_survivors >= MAX_SURVIVORS:
            break

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v12 done: %d attempts, %d survivors ===", n_attempts, n_survivors)

    frontier["final_stats"] = {
        "total_attempts":        n_attempts,
        "total_survivors":       n_survivors,
        "attempts_per_survivor": round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr":         top_cagr,
        "ts_final":              datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        log.info("  #%d hash=%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. "
            "Possible causes: banded routing fragments exposure vs single focused TQQQ sleeve; "
            "Band2/Band3 SSO/UPRO lower leverage may not compensate. "
            "Consider: (1) relaxing W3 gate, (2) allowing band1 higher sleeve 0.70." % n_attempts
        )
    else:
        verdict = (
            "%d survivors found. Top cell: %s (30yr CAGR %.2f%%). "
            "V7 reference (94f4559d): 30yr CAGR 36.1%%. "
            "Band breakdown: see frontier survivors."
            % (n_survivors, top3[0]["hash"] if top3 else "n/a", top_cagr * 100)
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr)
    note_entry = (
        f"\n## exp_v12_banded_basket FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}%\n"
        f"V7 ref 94f4559d: TQQQ sleeve=0.55 vix_max=18 30yr CAGR 36.1%\n"
        f"verdict: {verdict}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_v12 final: {n_attempts} attempts, {n_survivors} survivors, top_cagr={top_cagr*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
