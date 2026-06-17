"""exp_v8_hysteresis_reentry — Search cash_reentry_speed_days (asymmetric hysteresis).

Hypothesis: v6 tested SYMMETRIC ramping and failed because slow entry into leverage
missed bull starts. v8 tests ASYMMETRIC: instant defensive exit when VIX rises
through 22 (current behavior), but graduated re-entry when VIX falls back.
Captures post-spike bull bounces (2010 H2, 2020 Q2-Q3) where the strategy
currently sits in 50%+ cash too long.

Baseline: v5 winner hash 99ebe742 from exp_v5_trend_override_frontier.json.
  cash_buffer_band_low=-0.5, cash_buffer_band_mid=0.0, cash_buffer_band_high=0.5,
  inst_threshold=0.04, position_size_pct=0.08, flat sizing, kelly_fraction=0.2,
  trend_override: spy_ma_pct=0.05, vix_max=16.0, relaxed_inst=0.005.

Added feature (exp_v8 lever #3): cash_reentry_speed_days
  When VIX decreases through a band boundary, interpolate cash weight from
  prior band level to new (lower) band level over N days.
  When VIX increases (entering higher-cash band), behavior is instant.
  N=1 = instant snap (backward-compat default).

Search grid (8 values):
  cash_reentry_speed_days in [1, 2, 3, 5, 7, 10, 14, 20]

Reliability gates (all 4 must pass):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -15%
"""
from __future__ import annotations

import hashlib
import json
import logging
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
log = logging.getLogger("exp_v8")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v8_hysteresis_reentry_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v8_hysteresis_reentry_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Kill thresholds (same as v5/v6/v7)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.15   # -15%

# ── Universe (same as v5/v6/v7) ────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── Baseline config: v5 winner hash 99ebe742 ──────────────────────────────────
BASELINE = {
    # exp_indicator_search top survivor (c60d8d9c)
    "cash_buffer_band_low":  -0.5,
    "cash_buffer_band_mid":  0.0,
    "cash_buffer_band_high": 0.5,
    "inst_threshold":        0.04,
    "position_size_pct":     0.08,
    "position_sizing_mode":  "flat",
    "kelly_fraction":        0.2,
    # v5 trend-override winner (99ebe742)
    "trend_override_spy_ma_pct":   0.05,
    "trend_override_vix_max":      16.0,
    "trend_override_relaxed_inst": 0.005,
}

# ── Search space (lever #3 only) ───────────────────────────────────────────────
SEARCH_SPACE = {
    "cash_reentry_speed_days": [1, 2, 3, 5, 7, 10, 14, 20],
}

MAX_ATTEMPTS = 40


def _config_hash(params: dict) -> str:
    full = {**BASELINE, **params}
    s = json.dumps(full, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _make_backtest_config(params: dict, window: str, label: str) -> BacktestConfig:
    start, end = WINDOWS[window]
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        # Cash buffer — V4 graduated mode with baseline bands
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=BASELINE["cash_buffer_band_low"],
        cash_buffer_band_mid=BASELINE["cash_buffer_band_mid"],
        cash_buffer_band_high=BASELINE["cash_buffer_band_high"],
        # Signal gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=BASELINE["inst_threshold"],
        enable_recovery_mode=True,
        # Position sizing
        position_size_pct=BASELINE["position_size_pct"],
        position_sizing_mode=BASELINE["position_sizing_mode"],
        sizing_kelly_multiplier=BASELINE["kelly_fraction"],
        # Costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        # Trend override (v5 winner params)
        trend_override_enabled=True,
        trend_override_spy_ma_pct=BASELINE["trend_override_spy_ma_pct"],
        trend_override_vix_max=BASELINE["trend_override_vix_max"],
        trend_override_relaxed_inst=BASELINE["trend_override_relaxed_inst"],
        # Asymmetric hysteresis re-entry (v8 search param)
        cash_reentry_speed_days=int(params["cash_reentry_speed_days"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v8_{h}_{window}"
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
        return None


def _load_frontier() -> dict:
    if FRONTIER_FILE.exists():
        try:
            return json.loads(FRONTIER_FILE.read_text())
        except Exception:
            pass
    return {"survivors": [], "meta": {
        "W6_kill_threshold": KILL_W6_SHARPE,
        "W3_kill_threshold": KILL_W3_SHARPE,
        "precovid_kill_threshold": KILL_PRECOVID_SHARPE,
        "30yr_cagr_min": KILL_30YR_CAGR,
        "30yr_maxdd_min": KILL_30YR_MAXDD,
        "baseline_hash": "99ebe742",
        "baseline_notes": "v5 winner: trend_override spy_ma_pct=0.05 vix_max=16 relaxed_inst=0.005",
    }}


def _save_frontier(frontier: dict) -> None:
    FRONTIER_FILE.write_text(json.dumps(frontier, indent=2))


def _log_attempt(record: dict) -> None:
    with ATTEMPTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _git_commit_push(msg: str) -> None:
    try:
        subprocess.run(
            ["git", "add",
             "output/exp_v8_hysteresis_reentry_frontier.json",
             "output/exp_v8_hysteresis_reentry_attempts.jsonl"],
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
        f"\n## exp_v8_hysteresis_reentry FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_cagr={top_cagr*100:.2f}% (kill: W6≥{KILL_W6_SHARPE}, W3≥{KILL_W3_SHARPE}, "
        f"pre_covid≥{KILL_PRECOVID_SHARPE}, 30yr CAGR≥{KILL_30YR_CAGR*100:.1f}% MaxDD≥{KILL_30YR_MAXDD*100:.0f}%)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v8_hysteresis_reentry starting ===")
    log.info("Baseline: 99ebe742 (v5 winner, 30yr CAGR 6.67%%, W6 Sharpe 2.48, W3 Sharpe 2.36)")
    log.info("Kill thresholds: W6>=%.2f W3>=%.2f pre_covid>=%.2f 30yr_cagr>=%.1f%% 30yr_maxdd>=%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)
    log.info("Search: cash_reentry_speed_days in %s", SEARCH_SPACE["cash_reentry_speed_days"])
    log.info("Hypothesis: asymmetric — instant defensive exit, graduated re-entry")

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

    COMMIT_EVERY = 10
    top_cagr = max((s["30yr"]["cagr"] for s in survivors), default=0.0)

    all_speeds = SEARCH_SPACE["cash_reentry_speed_days"]

    for speed in all_speeds:
        if n_attempts >= MAX_ATTEMPTS:
            break

        params = {"cash_reentry_speed_days": speed}
        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        attempt_rec = {
            "attempt": n_attempts,
            "hash": h,
            "params": params,
            "ts": datetime.now().isoformat(),
            "outcome": "pending",
            "windows": {},
        }

        log.info("[%d/%d] testing %s: cash_reentry_speed_days=%d",
                 n_attempts, MAX_ATTEMPTS, h, speed)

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
                _git_commit_push(f"exp_v8 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v8 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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

        # Gate 4: 30yr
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

        log.info("  SURVIVOR #%d hash=%s speed=%dd: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, speed, w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)

        commit_msg = (
            f"exp_v8 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"reentry={speed}d"
        )
        _git_commit_push(commit_msg)

        if n_attempts % COMMIT_EVERY == 0:
            _git_commit_push(f"exp_v8 checkpoint: {n_attempts} attempts, {n_survivors} survivors")

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v8_hysteresis_reentry done: %d attempts, %d survivors ===", n_attempts, n_survivors)

    frontier["final_stats"] = {
        "total_attempts":  n_attempts,
        "total_survivors": n_survivors,
        "top_30yr_cagr":   top_cagr,
        "ts_final":        datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        log.info("  #%d hash=%s speed=%dd CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], s["params"]["cash_reentry_speed_days"],
                 s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])

    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. Asymmetric re-entry ramp may reduce W6/W3 "
            "Sharpe below kill thresholds. Check if N=1 (baseline) passes gates or "
            "consider lowering thresholds by 0.05." % n_attempts
        )
    else:
        best = top3[0]
        best_speed = best["params"]["cash_reentry_speed_days"]
        verdict = (
            "%d survivors found. Best reentry=%dd, hash=%s, "
            "30yr CAGR=%.2f%% vs baseline 6.67%%."
            % (n_survivors, best_speed, best["hash"], best["30yr"]["cagr"] * 100)
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr)

    _git_commit_push(
        f"exp_v8 final: {n_attempts} attempts, {n_survivors} survivors, top_cagr={top_cagr*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
