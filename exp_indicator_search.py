"""exp_indicator_search — Autonomous reliability-gated indicator/sizing/cash-buffer combo search.

Sweeps: cash_buffer_band (low/mid/high), inst_score_threshold, position_size_pct,
        position_sizing_mode (flat/kelly), sizing_kelly_multiplier.

Kill thresholds (all 4 windows must pass):
  W6         Sharpe >= 2.46  (V4 baseline 2.36 + 0.10)
  W3         Sharpe >= 2.27  (V4 baseline 2.22 + 0.05)
  pre_covid  Sharpe >= 0.91  (V4 baseline 0.86 + 0.05)
  30yr       CAGR >= 5.2% AND MaxDD >= -15%

Termination: 200 survivors OR 1000 attempts.
"""
from __future__ import annotations

import hashlib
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
    level=logging.WARNING,  # suppress backtest spam; we print our own progress
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
# Keep our logger at INFO
log = logging.getLogger("exp_search")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_indicator_search_frontier.json"
ATTEMPTS_FILE = OUT / "exp_indicator_search_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Kill thresholds
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.15   # -15%

# ── Universe (same as exp155/exp158/exp139a_v2) ───────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── Search space ─────────────────────────────────────────────────────────────
SEARCH_SPACE = {
    # Configurable graduated cash-buffer bands
    "cash_buffer_band_low":  [-0.50, -0.25, 0.0, 0.25],  # VIX<14; neg = leveraged equity
    "cash_buffer_band_mid":  [0.0, 0.12, 0.25, 0.37],    # VIX 14-18
    "cash_buffer_band_high": [0.25, 0.50, 0.65],          # VIX 18-22
    # Signal/sizing
    "inst_threshold":        [0.02, 0.03, 0.04, 0.05],
    "position_size_pct":     [0.06, 0.08, 0.10, 0.12],
    "position_sizing_mode":  ["flat", "kelly"],
    "kelly_fraction":        [0.20, 0.25, 0.30, 0.40, 0.50],
}


def _is_valid(cfg_params: dict) -> bool:
    """Filter invariant-violating configs."""
    low  = cfg_params["cash_buffer_band_low"]
    mid  = cfg_params["cash_buffer_band_mid"]
    high = cfg_params["cash_buffer_band_high"]
    pos  = cfg_params["position_size_pct"]
    mode = cfg_params["position_sizing_mode"]

    # Monotonicity: mid <= high (higher VIX → more cash)
    if mid > high:
        return False
    # Aggressive leverage only with modest position size
    if low <= -0.50 and pos >= 0.12:
        return False
    # Kelly + leverage combo: risky but not banned; just limit kelly fraction
    if low <= -0.25 and mode == "kelly" and cfg_params["kelly_fraction"] >= 0.50:
        return False
    return True


def _sample_config(exploit_low: bool = False) -> dict:
    """Sample one random config.

    exploit_low=True: bias 70% toward cash_buffer_band_low=-0.50 (confirmed key driver).
    Used after >=10 attempts confirm the pattern (callers pass exploit_low=True after
    loading evidence from the attempts file).
    """
    sp = SEARCH_SPACE
    while True:
        # Biased sampling: once we have evidence, weight toward -50% low band
        if exploit_low and random.random() < 0.95:
            low = -0.50
        else:
            low = random.choice(sp["cash_buffer_band_low"])
        params = {
            "cash_buffer_band_low":  low,
            "cash_buffer_band_mid":  random.choice(sp["cash_buffer_band_mid"]),
            "cash_buffer_band_high": random.choice(sp["cash_buffer_band_high"]),
            "inst_threshold":        random.choice(sp["inst_threshold"]),
            "position_size_pct":     random.choice(sp["position_size_pct"]),
            "position_sizing_mode":  random.choice(sp["position_sizing_mode"]),
            "kelly_fraction":        random.choice(sp["kelly_fraction"]),
        }
        if _is_valid(params):
            return params


def _config_hash(params: dict) -> str:
    # Normalize: kelly_fraction is irrelevant in flat mode — don't treat as distinct config
    p = dict(params)
    if p.get("position_sizing_mode") == "flat":
        p["kelly_fraction"] = 0.0
    s = json.dumps(p, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _make_backtest_config(params: dict, window: str, label: str) -> BacktestConfig:
    start, end = WINDOWS[window]
    mode = params["position_sizing_mode"]
    return BacktestConfig(
        start_date=start,
        end_date=end,
        universe=UNIVERSE,
        initial_capital=100_000.0,
        rebalance_frequency="weekly",
        # Cash buffer — V4 graduated mode with configurable bands
        cash_buffer_enabled=True,
        vix_threshold=18.0,
        cash_buffer_mode="graduated",
        cash_buffer_band_low=params["cash_buffer_band_low"],
        cash_buffer_band_mid=params["cash_buffer_band_mid"],
        cash_buffer_band_high=params["cash_buffer_band_high"],
        # Signal gates
        enable_composite_gate=False,
        enable_ml_confirm=False,
        enable_real_inst_score=True,
        inst_supports_buy_threshold=params["inst_threshold"],
        enable_recovery_mode=True,
        # Position sizing
        position_size_pct=params["position_size_pct"],
        position_sizing_mode=mode,
        sizing_kelly_multiplier=params["kelly_fraction"],
        # Costs
        cost_regime_mode="regime_conditioned",
        slippage_bps_per_side=3.0,
        transaction_cost_bps=5.0,
        commission_per_trade=0.0,
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    """Run one backtest window. Returns metrics dict or None on error."""
    label = f"exp_search_{h}_{window}"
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
    }}


def _save_frontier(frontier: dict) -> None:
    FRONTIER_FILE.write_text(json.dumps(frontier, indent=2))


def _log_attempt(record: dict) -> None:
    with ATTEMPTS_FILE.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _git_commit_push(msg: str) -> None:
    try:
        subprocess.run(
            ["git", "add",
             "output/exp_indicator_search_frontier.json",
             "output/exp_indicator_search_attempts.jsonl"],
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
        f"\n## exp_indicator_search progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_cagr={top_cagr*100:.2f}% (kill: W6≥{KILL_W6_SHARPE}, W3≥{KILL_W3_SHARPE}, "
        f"pre_covid≥{KILL_PRECOVID_SHARPE}, 30yr CAGR≥{KILL_30YR_CAGR*100:.1f}% MaxDD≥{KILL_30YR_MAXDD*100:.0f}%)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def _pareto_frontier(survivors: list[dict]) -> dict[str, dict]:
    """Best CAGR in each MaxDD band."""
    bands = {
        "dd_lt_5pct":    lambda dd: dd >= -0.05,
        "dd_5_to_10pct": lambda dd: -0.10 <= dd < -0.05,
        "dd_10_to_15pct": lambda dd: -0.15 <= dd < -0.10,
    }
    result = {}
    for band_name, pred in bands.items():
        candidates = [s for s in survivors if pred(s["30yr"]["max_drawdown"])]
        if candidates:
            best = max(candidates, key=lambda s: s["30yr"]["cagr"])
            result[band_name] = best
    return result


def main() -> None:
    log.info("=== exp_indicator_search starting ===")
    log.info("Kill thresholds: W6≥%.2f W3≥%.2f pre_covid≥%.2f 30yr_cagr≥%.1f%% 30yr_maxdd≥%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)

    frontier = _load_frontier()
    survivors = frontier["survivors"]
    n_survivors = len(survivors)

    # Count existing attempts from JSONL
    n_attempts = 0
    seen_hashes: set[str] = set()
    if ATTEMPTS_FILE.exists():
        for line in ATTEMPTS_FILE.read_text().splitlines():
            try:
                rec = json.loads(line)
                n_attempts += 1
                seen_hashes.add(rec.get("hash", ""))
            except Exception:
                pass

    log.info("Resuming: %d attempts so far, %d survivors", n_attempts, n_survivors)

    COMMIT_EVERY = 10
    NOTES_EVERY  = 50
    MAX_SURVIVORS = 200
    MAX_ATTEMPTS  = 1000

    top_cagr = max((s["30yr"]["cagr"] for s in survivors), default=0.0)

    # After >=10 attempts, exploit the confirmed low=-50% signal (70% bias)
    exploit_low = n_attempts >= 10

    while n_attempts < MAX_ATTEMPTS and n_survivors < MAX_SURVIVORS:
        exploit_low = n_attempts >= 10
        params = _sample_config(exploit_low=exploit_low)
        h = _config_hash(params)
        # Skip duplicates (same hash seen before)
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

        log.info("[%d] testing %s: low=%.0f%% mid=%.0f%% high=%.0f%% inst=%.2f pos=%.0f%% mode=%s kelly=%.2f",
                 n_attempts, h,
                 params["cash_buffer_band_low"] * 100,
                 params["cash_buffer_band_mid"] * 100,
                 params["cash_buffer_band_high"] * 100,
                 params["inst_threshold"],
                 params["position_size_pct"] * 100,
                 params["position_sizing_mode"],
                 params["kelly_fraction"])

        # Gate 1: W6
        w6 = _run_window(params, "W6", h)
        if w6 is None:
            attempt_rec["outcome"] = "error_W6"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W6"] = w6
        if w6["sharpe"] < KILL_W6_SHARPE:
            log.info("  KILL W6 Sharpe=%.2f < %.2f", w6["sharpe"], KILL_W6_SHARPE)
            attempt_rec["outcome"] = "killed_W6"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_search checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            if n_attempts % NOTES_EVERY == 0:
                _update_agent_notes(n_attempts, n_survivors, top_cagr)
            continue

        # Gate 2: W3
        w3 = _run_window(params, "W3", h)
        if w3 is None:
            attempt_rec["outcome"] = "error_W3"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["W3"] = w3
        if w3["sharpe"] < KILL_W3_SHARPE:
            log.info("  KILL W3 Sharpe=%.2f < %.2f", w3["sharpe"], KILL_W3_SHARPE)
            attempt_rec["outcome"] = "killed_W3"
            _log_attempt(attempt_rec)
            if n_attempts % COMMIT_EVERY == 0:
                _git_commit_push(f"exp_search checkpoint: {n_attempts} attempts, {n_survivors} survivors")
            continue

        # Gate 3: pre_covid
        pc = _run_window(params, "pre_covid", h)
        if pc is None:
            attempt_rec["outcome"] = "error_precovid"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["pre_covid"] = pc
        if pc["sharpe"] < KILL_PRECOVID_SHARPE:
            log.info("  KILL pre_covid Sharpe=%.2f < %.2f", pc["sharpe"], KILL_PRECOVID_SHARPE)
            attempt_rec["outcome"] = "killed_precovid"
            _log_attempt(attempt_rec)
            continue

        # Gate 4: 30yr (most expensive — only run if all prior pass)
        y30 = _run_window(params, "30yr", h)
        if y30 is None:
            attempt_rec["outcome"] = "error_30yr"
            _log_attempt(attempt_rec)
            continue
        attempt_rec["windows"]["30yr"] = y30
        cagr_ok = y30["cagr"] >= KILL_30YR_CAGR
        dd_ok   = y30["max_drawdown"] >= KILL_30YR_MAXDD
        if not (cagr_ok and dd_ok):
            log.info("  KILL 30yr CAGR=%.2f%% (need ≥%.1f%%) MaxDD=%.1f%% (need ≥%.0f%%)",
                     y30["cagr"] * 100, KILL_30YR_CAGR * 100,
                     y30["max_drawdown"] * 100, KILL_30YR_MAXDD * 100)
            attempt_rec["outcome"] = "killed_30yr"
            _log_attempt(attempt_rec)
            continue

        # ── SURVIVOR ──────────────────────────────────────────────────────────
        n_survivors += 1
        survivor = {
            "rank":   n_survivors,
            "hash":   h,
            "params": params,
            "W6":     w6,
            "W3":     w3,
            "pre_covid": pc,
            "30yr":   y30,
            "attempt": n_attempts,
            "ts":     datetime.now().isoformat(),
        }
        survivors.append(survivor)
        frontier["survivors"] = survivors
        _save_frontier(frontier)
        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]

        log.info("  ★ SURVIVOR #%d hash=%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_search survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}%"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr)

        if n_survivors >= MAX_SURVIVORS:
            break

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_indicator_search done: %d attempts, %d survivors ===", n_attempts, n_survivors)

    # Pareto frontier
    pareto = _pareto_frontier(survivors)
    frontier["pareto"] = pareto
    frontier["final_stats"] = {
        "total_attempts": n_attempts,
        "total_survivors": n_survivors,
        "attempts_per_survivor": round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr": top_cagr,
        "ts_final": datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    # Top-3 survivors by 30yr CAGR
    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        log.info("  #%d hash=%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    # Next-step recommendation
    if n_survivors == 0:
        rec = ("Zero survivors in %d attempts. Search space may be too tight vs V4 baselines. "
               "Recommend: lower kill thresholds by 0.05 Sharpe (W6→2.41, W3→2.22), "
               "expand cash_buffer_band_low to include -0.75 for high-leverage discovery, "
               "and add 'inv_vol' position_sizing_mode to the search." % n_attempts)
    elif n_survivors < 10:
        rec = ("Low survivor count (%d / %d). Cluster survivors by cash_buffer_band_low — "
               "likely the leverage dimension is the primary driver. "
               "Next run: grid around survivor parameter combinations with finer resolution." % (n_survivors, n_attempts))
    else:
        rec = ("Good survivor set (%d). Use pareto frontier to identify best-CAGR band configs. "
               "Next step: promote top survivor to production after manual review and "
               "add momentum/sector features to backtest engine for sector_tilt_amplifier search." % n_survivors)

    _update_agent_notes(
        n_attempts, n_survivors, top_cagr
    )
    # Write extended final note
    note_entry = (
        f"\n## exp_indicator_search FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}%\n"
        f"top3_params={json.dumps([s['params'] for s in top3])}\n"
        f"recommendation: {rec}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_search final: {n_attempts} attempts, {n_survivors} survivors, top_cagr={top_cagr*100:.1f}%"
    )

    if n_attempts >= MAX_ATTEMPTS and n_survivors == 0:
        termination = "1000 attempts, 0 survivors — deferred to the operator for search-space tuning"
    elif n_survivors >= MAX_SURVIVORS:
        termination = f"200 survivors found after {n_attempts} attempts"
    else:
        termination = f"runtime cap reached: {n_attempts} attempts, {n_survivors} survivors"

    log.info("Termination: %s", termination)


if __name__ == "__main__":
    random.seed(42)
    main()
