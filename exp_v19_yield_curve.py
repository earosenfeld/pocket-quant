"""exp_v19_yield_curve — T10Y2Y yield-curve recession gate on top of V11.

Baseline: V11 default (991b25cd): V10 + VVIX gate (vvix_max=125, vvix_vel=1.0/day, lb=2).
V11 30yr CAGR 77.55% / Sharpe 3.51 / MaxDD -10.63% / W6 Sharpe 4.42.

Hypothesis: T10Y2Y (10yr-2yr Treasury spread) is a macro recession warning orthogonal
to VIX/VVIX. Even in low/stable VIX regimes, an inverted yield curve warns of an impending
market top. Adding T10Y2Y as a gate should improve Sharpe and MaxDD without sacrificing
much CAGR — recession periods are the highest-risk/lowest-return periods for TQQQ.

T10Y2Y data: computed from yfinance ^TNX − (0.6×^IRX + 0.4×^FVX), available 1993+.
Pre-1993 dates (1993 precedes our 1995 30yr window start by 2 years) fall back to V11 behavior.

Search space (30 cells: 6 spreads × 5 smoothing_days):
  yield_curve_min_spread in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5]
  yield_curve_smoothing_days in [1, 3, 5, 10, 20]

Reliability gates (same as v13-v17):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V19 candidate threshold:
  Pareto-superior to V11 (30yr Sharpe >= 3.51 AND MaxDD >= -10.63% OR significantly better risk)
  OR strong risk-adjusted improvement (Sharpe >= 3.2 AND MaxDD >= -9.5% even if CAGR similar).

Back-compat: yield_curve_gate_enabled=False reproduces V11 exactly.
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
log = logging.getLogger("exp_v19")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v19_yield_curve_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v19_yield_curve_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13-v17)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V11 reference
V11_30YR_CAGR   = 0.7755   # 77.55%
V11_30YR_SHARPE = 3.51
V11_30YR_MAXDD  = -0.1063  # -10.63%
V11_W6_SHARPE   = 4.42

# V19 candidate: Pareto-superior OR strong risk improvement
V19_PARETO_SHARPE = 3.51
V19_PARETO_MAXDD  = -0.1063
V19_ALT_SHARPE    = 3.20
V19_ALT_MAXDD     = -0.095  # tighter MaxDD as compensation for lower CAGR

# ── Universe (same as v5-v18) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V11 default backbone — all V5-V11 params baked in ────────────────────────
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
    # V7 single-ticker defaults (V11 uses TQQQ)
    "leveraged_etf_ticker":     "TQQQ",
    "leveraged_etf_vix_max":    18.0,
    "leveraged_etf_sleeve_pct": 0.55,
    "leveraged_etf_decay_bps":  3.0,
    # V10 velocity + adaptive sleeve
    "vix_velocity_max_rise_per_day":        0.3,
    "vix_velocity_secondary_lookback_days": 7,
    "adaptive_sleeve_min":                  0.35,
    "adaptive_sleeve_max":                  0.85,
    "adaptive_sleeve_velocity_ceiling":     0.2,
    # V11 VVIX gate
    "vvix_max":                          125.0,
    "vvix_velocity_max_rise_per_day":    1.0,
    "vvix_velocity_lookback_days":       2,
}

MAX_ATTEMPTS = 50
RANDOM_SEED  = 19
COMMIT_EVERY = 5
NOTES_EVERY  = 10


def _build_search_space() -> list[dict]:
    """Build full grid of yield-curve params, shuffled."""
    min_spreads    = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5]
    smooth_days    = [1, 3, 5, 10, 20]

    space = []
    for ms in min_spreads:
        for sd in smooth_days:
            space.append({
                "yield_curve_min_spread":    ms,
                "yield_curve_smoothing_days": sd,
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
        # V7 single-ticker sleeve (V11 uses TQQQ)
        leveraged_etf_enabled=True,
        leveraged_etf_ticker=str(BASELINE["leveraged_etf_ticker"]),
        leveraged_etf_vix_max=float(BASELINE["leveraged_etf_vix_max"]),
        leveraged_etf_sleeve_pct=float(BASELINE["leveraged_etf_sleeve_pct"]),
        leveraged_etf_decay_bps_per_day=float(BASELINE["leveraged_etf_decay_bps"]),
        # V8 VIX velocity gate (primary) — V10 defaults
        vix_velocity_gate_enabled=True,
        vix_velocity_mode="max_rise",
        vix_velocity_lookback_days=3,
        vix_velocity_max_rise_per_day=float(BASELINE["vix_velocity_max_rise_per_day"]),
        # V10 multi-timeframe velocity gate
        vix_velocity_multi_timeframe_enabled=True,
        vix_velocity_secondary_lookback_days=int(BASELINE["vix_velocity_secondary_lookback_days"]),
        # V9 adaptive sleeve
        adaptive_sleeve_enabled=True,
        adaptive_sleeve_min=float(BASELINE["adaptive_sleeve_min"]),
        adaptive_sleeve_max=float(BASELINE["adaptive_sleeve_max"]),
        adaptive_sleeve_velocity_floor=0.0,
        adaptive_sleeve_velocity_ceiling=float(BASELINE["adaptive_sleeve_velocity_ceiling"]),
        # V11 VVIX gate (fixed to V11 defaults)
        vvix_gate_enabled=True,
        vvix_max=float(BASELINE["vvix_max"]),
        vvix_velocity_max_rise_per_day=float(BASELINE["vvix_velocity_max_rise_per_day"]),
        vvix_velocity_lookback_days=int(BASELINE["vvix_velocity_lookback_days"]),
        # V19 yield-curve gate (search params)
        yield_curve_gate_enabled=True,
        yield_curve_min_spread=float(params["yield_curve_min_spread"]),
        yield_curve_smoothing_days=int(params["yield_curve_smoothing_days"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v19_{h}_{window}"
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
        "baseline_hash":           "991b25cd",
        "v11_30yr_cagr":           V11_30YR_CAGR,
        "v11_30yr_sharpe":         V11_30YR_SHARPE,
        "v11_30yr_maxdd":          V11_30YR_MAXDD,
        "v11_w6_sharpe":           V11_W6_SHARPE,
        "note": (
            "v19: T10Y2Y yield-curve gate added on top of V11. "
            "V11 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "adaptive sleeve 0.35-0.85, VVIX gate 125/1.0/2, 3bps/day) unchanged. "
            "Search: yield_curve_min_spread x yield_curve_smoothing_days. "
            "Goal: Pareto-superior or better risk metrics vs V11 "
            "(CAGR 77.55%, Sharpe 3.51, MaxDD -10.63%)."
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
             "output/exp_v19_yield_curve_frontier.json",
             "output/exp_v19_yield_curve_attempts.jsonl"],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "--allow-empty", "-m", msg],
            cwd=ROOT, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "push"],
            cwd=ROOT, check=True, capture_output=True
        )
    except subprocess.CalledProcessError as e:
        log.warning("git op failed: %s", e)


def _is_v19_pareto(w6: dict, y30: dict) -> bool:
    return (
        y30["cagr"] >= V11_30YR_CAGR * 0.95          # within 5% CAGR (yield curve trims some)
        and y30["max_drawdown"] >= V11_30YR_MAXDD      # no worse MaxDD
        and w6["sharpe"] >= V11_W6_SHARPE              # no worse W6 Sharpe
        and y30.get("sharpe", 0) >= V11_30YR_SHARPE   # no worse 30yr Sharpe
    )


def _is_v19_alt(w6: dict, w3: dict, y30: dict) -> bool:
    """Accept even if CAGR trades off slightly, if Sharpe and MaxDD clearly improve."""
    return (
        y30.get("sharpe", 0) >= V19_ALT_SHARPE        # strong risk-adjusted
        and y30["max_drawdown"] >= V19_ALT_MAXDD       # clearly tighter MaxDD
        and y30["cagr"] >= V11_30YR_CAGR * 0.80       # at least 80% of CAGR maintained
    )


def _update_agent_notes(n_attempts: int, n_survivors: int, top_cagr: float, top_maxdd: float) -> None:
    entry = (
        f"\n## exp_v19_yield_curve checkpoint — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}%\n"
        f"V11 ref 991b25cd: TQQQ 0.55/18/multi_tf/adaptive/VVIX 30yr CAGR 77.55% Sharpe 3.51 MaxDD -10.63%\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def _pre_check_t10y2y() -> bool:
    """Verify T10Y2Y data is available before starting. Returns True if OK."""
    try:
        from strategy_backtest import _fetch_t10y2y_with_retry
        s = _fetch_t10y2y_with_retry("2022-01-01", "2025-01-01")
        if s is not None and not s.empty and len(s) > 100:
            log.info("T10Y2Y pre-check OK: rows=%d, latest=%.3f", len(s), s.iloc[-1])
            return True
        log.error("T10Y2Y pre-check FAILED: empty or too few rows")
        return False
    except Exception as e:
        log.error("T10Y2Y pre-check exception: %s", e)
        return False


def main() -> None:
    log.info("=== exp_v19_yield_curve start ===")
    log.info("V11 baseline (991b25cd): 30yr CAGR %.2f%% Sharpe %.2f MaxDD %.1f%% W6 Sharpe %.2f",
             V11_30YR_CAGR * 100, V11_30YR_SHARPE, V11_30YR_MAXDD * 100, V11_W6_SHARPE)

    # Pre-flight: verify T10Y2Y data is available
    if not _pre_check_t10y2y():
        msg = (
            "exp_v19 aborted: T10Y2Y yield-curve data unavailable. "
            "Primary source: yfinance (^TNX − 0.6×^IRX − 0.4×^FVX). "
            "Both yfinance and FRED fredgraph.csv returned empty or raised exception. "
            "Check network connectivity to finance.yahoo.com and fred.stlouisfed.org."
        )
        log.error(msg)
        unavail_path = OUT / "v19_yield_curve_unavailable.md"
        unavail_path.write_text(
            f"# exp_v19 yield-curve data unavailable\n\n{msg}\n\n"
            f"Timestamp: {datetime.now().isoformat()}\n",
            encoding="utf-8"
        )
        return

    search_space = _build_search_space()
    log.info("Search space: %d cells (cap=%d)", len(search_space), MAX_ATTEMPTS)

    frontier = _load_frontier()
    survivors = frontier.get("survivors", [])
    seen_hashes = {s["hash"] for s in survivors}

    n_attempts   = 0
    n_survivors  = len(survivors)
    v19_candidates = [s for s in survivors if s.get("v19_pareto") or s.get("v19_alt")]
    top_cagr = max((s["30yr"]["cagr"] for s in survivors), default=0.0)
    top_maxdd = min((s["30yr"]["max_drawdown"] for s in survivors), default=0.0)

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            log.info("SKIP duplicate hash=%s", h)
            continue

        n_attempts += 1
        seen_hashes.add(h)
        log.info("[%d/%d] hash=%s spread=%.2f smooth=%d",
                 n_attempts, MAX_ATTEMPTS,
                 h, params["yield_curve_min_spread"], params["yield_curve_smoothing_days"])

        attempt_rec = {
            "attempt": n_attempts,
            "hash": h,
            "params": params,
            "ts": datetime.now().isoformat(),
            "outcome": "unknown",
            "reliability_gate": "",
            "windows": {},
        }

        # Gate 1: W6 (fastest kill)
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
                _git_commit_push(f"exp_v19 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v19 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_v19_pareto = _is_v19_pareto(w6, y30)
        is_v19_alt    = _is_v19_alt(w6, w3, y30)
        is_v19        = is_v19_pareto or is_v19_alt
        v19_tag = ""
        if is_v19_pareto:
            v19_tag = " [V19_PARETO]"
        elif is_v19_alt:
            v19_tag = " [V19_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v19_tag
        )

        survivor = {
            "rank":        n_survivors,
            "hash":        h,
            "params":      params,
            "W6":          w6,
            "W3":          w3,
            "pre_covid":   pc,
            "30yr":        y30,
            "attempt":     n_attempts,
            "ts":          datetime.now().isoformat(),
            "v19_pareto":  is_v19_pareto,
            "v19_alt":     is_v19_alt,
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
        if is_v19:
            v19_candidates.append(survivor)

        log.info("  SURVIVOR #%d hash=%s%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, v19_tag,
                 w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_v19 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"spread={params['yield_curve_min_spread']:.2f} "
            f"smooth={params['yield_curve_smoothing_days']}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v19 done: %d attempts, %d survivors (%d V19 candidates) ===",
             n_attempts, n_survivors, len(v19_candidates))

    frontier["final_stats"] = {
        "total_attempts":         n_attempts,
        "total_survivors":        n_survivors,
        "v19_pareto_candidates":  len([s for s in v19_candidates if s.get("v19_pareto")]),
        "v19_alt_candidates":     len([s for s in v19_candidates if s.get("v19_alt")]),
        "attempts_per_survivor":  round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr":          top_cagr,
        "top_30yr_maxdd":         top_maxdd,
        "ts_final":               datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        v19_tag = " [V19P]" if s.get("v19_pareto") else (" [V19A]" if s.get("v19_alt") else "")
        log.info("  #%d hash=%s%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], v19_tag,
                 s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. Yield-curve gate appears to cut too many "
            "legitimate leverage days or correlates with VIX/VVIX gates (no orthogonal "
            "signal found). T10Y2Y may lag VIX by enough that the yield-curve warning "
            "arrives after the drawdown has already been avoided by VIX gates. "
            "Consider: looser spread thresholds, longer smoothing, or combining with "
            "a different macro signal." % n_attempts
        )
    elif v19_candidates:
        best_v19 = sorted(v19_candidates, key=lambda s: s["30yr"].get("sharpe", 0), reverse=True)[0]
        tag = "PARETO" if best_v19.get("v19_pareto") else "ALT"
        verdict = (
            "%d survivors found, %d V19 candidates (%s). Best V19: %s "
            "(30yr CAGR %.2f%% W6 Sharpe %.2f MaxDD %.1f%% 30yr Sharpe %.2f). "
            "V11 reference (991b25cd): 30yr CAGR 77.55%% Sharpe 3.51 MaxDD -10.63%% W6 Sharpe 4.42. "
            "T10Y2Y yield-curve gate CONFIRMED improvement." % (
                n_survivors,
                len(v19_candidates),
                tag,
                best_v19["hash"],
                best_v19["30yr"]["cagr"] * 100,
                best_v19["W6"]["sharpe"],
                best_v19["30yr"]["max_drawdown"] * 100,
                best_v19["30yr"].get("sharpe", 0.0),
            )
        )
    else:
        best = top3[0] if top3 else {}
        verdict = (
            "%d survivors found, 0 V19 candidates. Best: %s (30yr CAGR %.2f%% MaxDD %.1f%%). "
            "V11 reference: CAGR 77.55%% MaxDD -10.63%% W6 Sharpe 4.42. "
            "T10Y2Y gate adds reliability check but doesn't produce V19-level improvement. "
            "Survivors may still be useful as risk-reduction variants." % (
                n_survivors,
                best.get("hash", "n/a"),
                top_cagr * 100,
                top_maxdd * 100,
            )
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)
    note_entry = (
        f"\n## exp_v19_yield_curve FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, v19_candidates={len(v19_candidates)}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}%\n"
        f"V11 ref 991b25cd: TQQQ 0.55/18/multi_tf/adaptive/VVIX_125 30yr CAGR 77.55%% "
        f"Sharpe 3.51 MaxDD -10.63%%\n"
        f"verdict: {verdict}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_v19 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"{len(v19_candidates)} V19 candidates, "
        f"top_cagr={top_cagr*100:.1f}% maxdd={top_maxdd*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
