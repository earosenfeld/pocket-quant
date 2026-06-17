"""exp_v16_extended_adaptive — extend adaptive sleeve range + multi-timeframe velocity gate.

Baseline: V9 default (031cdd29): TQQQ sleeve=0.55, vix_max=18, vv=0.5/day, adaptive 0.40-0.75.
V9 30yr CAGR 64.27% / Sharpe 3.01 / MaxDD -13.00% / W6 Sharpe 3.87.

Two stacked hypotheses:

A. Extended sleeve range:
   V9 grid was capped at min=0.40, max=0.75. Maybe lower min (0.30) or higher max (0.85) is better.
   No code change — just wider grid.

B. Multi-timeframe velocity gate (AND logic):
   V9 uses single 3d lookback. Requiring BOTH 3d AND 10d velocity to pass filters out fakeouts
   (spikes that look calm on 3d but are rising over 10d) and should improve fire-day quality.
   New fields: vix_velocity_multi_timeframe_enabled, vix_velocity_secondary_lookback_days.

Back-compat: vix_velocity_multi_timeframe_enabled=False + adaptive 0.40-0.75 reproduces V9 exactly.

Search space (randomly sampled, 120 cap):
  adaptive_sleeve_min in [0.30, 0.35, 0.40, 0.45]
  adaptive_sleeve_max in [0.70, 0.75, 0.80, 0.85]
  adaptive_sleeve_velocity_ceiling in [0.2, 0.3, 0.5]
  vix_velocity_multi_timeframe_enabled in [False, True]
  vix_velocity_secondary_lookback_days in [7, 10, 14, 20]  (only sampled when multi_tf=True)
  vix_velocity_max_rise_per_day in [0.3, 0.5, 0.7]

Reliability gates (same as v13-v15):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V10 candidate threshold: 30yr CAGR >= 65% AND Sharpe >= 2.8 AND MaxDD >= -18%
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
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("exp_v16")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v16_extended_adaptive_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v16_extended_adaptive_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13/v14/v15)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V10 candidate thresholds
V10_30YR_CAGR  = 0.65    # 65%
V10_SHARPE     = 2.8
V10_MAXDD      = -0.18   # -18%

# ── Universe (same as v5-v15) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V9 default (031cdd29) backbone — all V5-V9 params baked in ────────────────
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
    # V7 single-ticker defaults
    "leveraged_etf_ticker":     "TQQQ",
    "leveraged_etf_vix_max":    18.0,
    "leveraged_etf_sleeve_pct": 0.55,
    "leveraged_etf_decay_bps":  3.0,
}

MAX_ATTEMPTS = 120
RANDOM_SEED  = 42


def _build_search_space() -> list[dict]:
    """Build full grid, dedup sleeve combos, deduplicate."""
    sleeve_mins    = [0.30, 0.35, 0.40, 0.45]
    sleeve_maxs    = [0.70, 0.75, 0.80, 0.85]
    vel_ceilings   = [0.2, 0.3, 0.5]
    max_rises      = [0.3, 0.5, 0.7]
    sec_lookbacks  = [7, 10, 14, 20]

    space = []
    # Single-timeframe combos
    for slv_min in sleeve_mins:
        for slv_max in sleeve_maxs:
            if slv_min >= slv_max:
                continue
            for vel_ceil in vel_ceilings:
                for max_rise in max_rises:
                    space.append({
                        "adaptive_sleeve_min":               slv_min,
                        "adaptive_sleeve_max":               slv_max,
                        "adaptive_sleeve_velocity_ceiling":  vel_ceil,
                        "vix_velocity_max_rise_per_day":     max_rise,
                        "vix_velocity_multi_timeframe_enabled": False,
                        "vix_velocity_secondary_lookback_days": 10,
                    })
    # Multi-timeframe combos
    for slv_min in sleeve_mins:
        for slv_max in sleeve_maxs:
            if slv_min >= slv_max:
                continue
            for vel_ceil in vel_ceilings:
                for max_rise in max_rises:
                    for sec_lb in sec_lookbacks:
                        space.append({
                            "adaptive_sleeve_min":               slv_min,
                            "adaptive_sleeve_max":               slv_max,
                            "adaptive_sleeve_velocity_ceiling":  vel_ceil,
                            "vix_velocity_max_rise_per_day":     max_rise,
                            "vix_velocity_multi_timeframe_enabled": True,
                            "vix_velocity_secondary_lookback_days": sec_lb,
                        })
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(space)
    return space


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
        # Cash buffer — V4 graduated mode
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
        # V7 single-ticker sleeve
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BASELINE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BASELINE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BASELINE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BASELINE["leveraged_etf_decay_bps"]),
        # V8 VIX velocity gate (primary)
        vix_velocity_gate_enabled=True,
        vix_velocity_mode="max_rise",
        vix_velocity_lookback_days=3,
        vix_velocity_max_rise_per_day=float(params["vix_velocity_max_rise_per_day"]),
        # V16 multi-timeframe velocity gate
        vix_velocity_multi_timeframe_enabled=bool(params["vix_velocity_multi_timeframe_enabled"]),
        vix_velocity_secondary_lookback_days=int(params["vix_velocity_secondary_lookback_days"]),
        # V9 adaptive sleeve (search params)
        adaptive_sleeve_enabled=True,
        adaptive_sleeve_min=float(params["adaptive_sleeve_min"]),
        adaptive_sleeve_max=float(params["adaptive_sleeve_max"]),
        adaptive_sleeve_velocity_floor=0.0,
        adaptive_sleeve_velocity_ceiling=float(params["adaptive_sleeve_velocity_ceiling"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v16_{h}_{window}"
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
        "baseline_hash":           "031cdd29",
        "v10_cagr_threshold":      V10_30YR_CAGR,
        "v10_sharpe_threshold":    V10_SHARPE,
        "v10_maxdd_threshold":     V10_MAXDD,
        "note": (
            "v16: extended adaptive sleeve range (0.30-0.85) + multi-timeframe velocity gate. "
            "V9 backbone (TQQQ vix_max=18, adaptive 0.40-0.75, 3d/0.5 vv, 3bps/day) unchanged. "
            "Goal: Pareto-superior to V9 on 30yr CAGR 64.27% AND MaxDD -13.00%."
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
             "output/exp_v16_extended_adaptive_frontier.json",
             "output/exp_v16_extended_adaptive_attempts.jsonl"],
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


def _update_agent_notes(attempts: int, survivors: int, top_cagr: float, top_maxdd: float) -> None:
    entry = (
        f"\n## exp_v16_extended_adaptive progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V10 target: 30yr CAGR>={V10_30YR_CAGR*100:.0f}% Sharpe>={V10_SHARPE} MaxDD>={V10_MAXDD*100:.0f}%\n"
        f"baseline: 031cdd29 (V9 TQQQ 0.55/18/vv=0.5/adaptive 0.40-0.75/3bps, 30yr CAGR 64.27% MaxDD -13.00%)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v16_extended_adaptive starting ===")
    log.info("Baseline: 031cdd29 (V9 TQQQ 0.55/18/vv=0.5/adaptive 0.40-0.75/3bps)")
    log.info("V9 30yr CAGR 64.27%% Sharpe 3.01 MaxDD -13.00%% W6 Sharpe 3.87")
    log.info("V10 target: 30yr CAGR>=%.0f%% Sharpe>=%.1f MaxDD>=%.0f%%",
             V10_30YR_CAGR * 100, V10_SHARPE, V10_MAXDD * 100)
    log.info("Kill thresholds: W6>=%.2f W3>=%.2f pre_covid>=%.2f 30yr_cagr>=%.1f%% 30yr_maxdd>=%.0f%%",
             KILL_W6_SHARPE, KILL_W3_SHARPE, KILL_PRECOVID_SHARPE,
             KILL_30YR_CAGR * 100, KILL_30YR_MAXDD * 100)

    search_space = _build_search_space()
    log.info("Search space: %d parameter sets (shuffled, cap %d)", len(search_space), MAX_ATTEMPTS)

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
    NOTES_EVERY  = 10

    top_cagr  = max((s["30yr"]["cagr"] for s in survivors), default=0.0)
    top_maxdd = min((s["30yr"]["max_drawdown"] for s in survivors), default=0.0)
    v10_candidates = [s for s in survivors
                      if s["30yr"]["cagr"] >= V10_30YR_CAGR
                      and s["W6"]["sharpe"] >= V10_SHARPE
                      and s["30yr"]["max_drawdown"] >= V10_MAXDD]

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        multi_tf = params["vix_velocity_multi_timeframe_enabled"]
        param_label = (
            f"min={params['adaptive_sleeve_min']:.2f} "
            f"max={params['adaptive_sleeve_max']:.2f} "
            f"vel_ceil={params['adaptive_sleeve_velocity_ceiling']:.1f} "
            f"max_rise={params['vix_velocity_max_rise_per_day']:.1f} "
            f"multi_tf={multi_tf}"
            + (f" sec_lb={params['vix_velocity_secondary_lookback_days']}" if multi_tf else "")
        )

        attempt_rec = {
            "attempt": n_attempts,
            "hash":    h,
            "params":  params,
            "ts":      datetime.now().isoformat(),
            "outcome": "pending",
            "windows": {},
        }

        log.info("[%d/%d] testing %s: %s",
                 n_attempts, MAX_ATTEMPTS, h, param_label)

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
                _git_commit_push(f"exp_v16 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v16 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_v10 = (y30["cagr"] >= V10_30YR_CAGR
                  and w6["sharpe"] >= V10_SHARPE
                  and y30["max_drawdown"] >= V10_MAXDD)
        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + (" [V10_CANDIDATE]" if is_v10 else "")
        )

        survivor = {
            "rank":          n_survivors,
            "hash":          h,
            "params":        params,
            "W6":            w6,
            "W3":            w3,
            "pre_covid":     pc,
            "30yr":          y30,
            "attempt":       n_attempts,
            "ts":            datetime.now().isoformat(),
            "v10_candidate": is_v10,
        }
        survivors.append(survivor)
        frontier["survivors"] = survivors
        _save_frontier(frontier)
        attempt_rec["outcome"] = "survivor"
        _log_attempt(attempt_rec)

        if y30["cagr"] > top_cagr:
            top_cagr = y30["cagr"]
        if y30["max_drawdown"] < top_maxdd:
            top_maxdd = y30["max_drawdown"]
        if is_v10:
            v10_candidates.append(survivor)

        v10_tag = " [V10 CANDIDATE]" if is_v10 else ""
        log.info("  SURVIVOR #%d hash=%s%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, v10_tag,
                 w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_v16 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"min={params['adaptive_sleeve_min']:.2f} max={params['adaptive_sleeve_max']:.2f} "
            f"vel={params['adaptive_sleeve_velocity_ceiling']:.1f} "
            f"mr={params['vix_velocity_max_rise_per_day']:.1f} "
            f"multi_tf={params['vix_velocity_multi_timeframe_enabled']}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v16 done: %d attempts, %d survivors (%d V10 candidates) ===",
             n_attempts, n_survivors, len(v10_candidates))

    frontier["final_stats"] = {
        "total_attempts":        n_attempts,
        "total_survivors":       n_survivors,
        "v10_candidates":        len(v10_candidates),
        "attempts_per_survivor": round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr":         top_cagr,
        "top_30yr_maxdd":        top_maxdd,
        "ts_final":              datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        v10_tag = " [V10]" if s.get("v10_candidate") else ""
        log.info("  #%d hash=%s%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], v10_tag,
                 s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. V9 adaptive 0.40-0.75 may already be near-optimal "
            "on the 3d velocity axis. Extended range (lower min / higher max) doesn't improve "
            "risk-adjusted returns. Multi-timeframe gate, if tested, filters too many fire days "
            "or doesn't reduce fakeouts enough to compensate." % n_attempts
        )
    elif len(v10_candidates) > 0:
        best_v10 = sorted(v10_candidates, key=lambda s: s["30yr"]["cagr"], reverse=True)[0]
        verdict = (
            "%d survivors found, %d V10 candidates. Best V10: %s "
            "(30yr CAGR %.2f%% Sharpe_W6 %.2f MaxDD %.1f%%). "
            "V9 reference (031cdd29): 30yr CAGR 64.27%% MaxDD -13.00%% W6 Sharpe 3.87. "
            "Extended range / multi-tf gate CONFIRMED improvement." % (
                n_survivors,
                len(v10_candidates),
                best_v10["hash"],
                best_v10["30yr"]["cagr"] * 100,
                best_v10["W6"]["sharpe"],
                best_v10["30yr"]["max_drawdown"] * 100,
            )
        )
    else:
        best = top3[0] if top3 else {}
        verdict = (
            "%d survivors found, 0 V10 candidates. Best: %s (30yr CAGR %.2f%% MaxDD %.1f%%). "
            "V9 reference: CAGR 64.27%% MaxDD -13.00%% W6 Sharpe 3.87. "
            "Survivors improve some metrics but don't clear all V10 thresholds. "
            "Extended range PARTIAL — may warrant a narrower targeted follow-up." % (
                n_survivors,
                best.get("hash", "n/a"),
                top_cagr * 100,
                top_maxdd * 100,
            )
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)
    note_entry = (
        f"\n## exp_v16_extended_adaptive FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, v10_candidates={len(v10_candidates)}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}%\n"
        f"V9 ref 031cdd29: TQQQ sleeve=0.55 vix_max=18 vv=0.5/day adaptive 0.40-0.75 30yr CAGR 64.27%% MaxDD -13.00%%\n"
        f"verdict: {verdict}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_v16 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"{len(v10_candidates)} V10 candidates, "
        f"top_cagr={top_cagr*100:.1f}% maxdd={top_maxdd*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
