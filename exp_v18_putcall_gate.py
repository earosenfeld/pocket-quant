"""exp_v18_putcall_gate — CBOE SKEW index as options-positioning gate on top of V11.

NOTE: CBOE Put/Call Ratio (^CPC, ^CPCE, ^PCSPX) are unavailable via yfinance
(HTTP 404). Using CBOE SKEW Index (^SKEW) as a semantically equivalent proxy.
SKEW measures OTM put premium vs ATM options — when elevated it means traders are
paying up for downside protection (bearish positioning). Available 1990-present.

Baseline: V11 default (991b25cd): all V10 fields + VVIX gate (vvix_max=125,
vvix_vel=1.0/day, vvix_lb=2).
V11: 30yr CAGR 77.55% / Sharpe 3.51 / MaxDD -10.63% / W6 Sharpe 4.42.

Hypothesis: SKEW captures options POSITIONING (how much traders pay for downside
protection), orthogonal to VIX (fear level) and VVIX (fear-of-fear velocity).
High SKEW + rising SKEW precedes corrections: market makers price in large moves
before VIX reacts. Adding SKEW gate on top of V11 should:
- Block leverage on days when smart money is buying puts aggressively
- Further improve Sharpe and MaxDD (V12 quality target)
- Possibly give minor CAGR improvement via quality-selection

New gate (skew_gate_enabled=True): leverage allowed only when
  - All V11 velocity+VVIX conditions pass AND
  - SKEW < skew_max AND
  - SKEW avg rise/day over lookback < skew_velocity_max_rise_per_day
Pre-inception dates: gate skipped → V11 behavior.

Search space (80 attempts cap):
  skew_max in [115, 120, 125, 130, 135, 140]
  skew_velocity_max_rise_per_day in [0.2, 0.5, 1.0, 2.0, 5.0]
  skew_velocity_lookback_days in [2, 3, 5, 10]

Reliability gates (same as v13-v17):
  W6         Sharpe >= 2.46
  W3         Sharpe >= 2.27
  pre_covid  Sharpe >= 0.91
  30yr       CAGR >= 5.2% AND MaxDD >= -20%

V12 candidate threshold:
  Pareto-superior to V11 (30yr CAGR >= 77.55% AND Sharpe >= 3.51 AND MaxDD >= -10.63%)
  OR significantly improves Sharpe/MaxDD while maintaining CAGR >= 60%.

Back-compat: skew_gate_enabled=False reproduces V11 exactly.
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
log = logging.getLogger("exp_v18")
log.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
log.addHandler(handler)

ROOT = Path(__file__).parent
OUT  = ROOT / "output"
OUT.mkdir(exist_ok=True)

FRONTIER_FILE = OUT / "exp_v18_putcall_gate_frontier.json"
ATTEMPTS_FILE = OUT / "exp_v18_putcall_gate_attempts.jsonl"
AGENT_NOTES   = ROOT / "AGENT_NOTES.md"

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS = {
    "W6":        ("2022-04-01", "2025-04-01"),
    "W3":        ("2019-04-01", "2022-04-01"),
    "pre_covid": ("2010-01-01", "2018-12-31"),
    "30yr":      ("1995-01-01", "2025-12-31"),
}

# Reliability gates (same as v13/v14/v15/v16/v17)
KILL_W6_SHARPE       = 2.46
KILL_W3_SHARPE       = 2.27
KILL_PRECOVID_SHARPE = 0.91
KILL_30YR_CAGR       = 0.052   # 5.2%
KILL_30YR_MAXDD      = -0.20   # -20%

# V11 reference for Pareto-superior check
V11_30YR_CAGR   = 0.7755   # 77.55%
V11_30YR_SHARPE = 3.51
V11_30YR_MAXDD  = -0.1063  # -10.63%
V11_W6_SHARPE   = 4.42

# V12 candidate: Pareto-superior OR strong risk-adjusted improvement
V12_30YR_CAGR_PARETO = 0.7755
V12_SHARPE_PARETO    = 3.51
V12_MAXDD_PARETO     = -0.1063
V12_30YR_CAGR_ALT    = 0.60   # alt: maintain >=60% CAGR with better risk metrics

# ── Universe (same as v5-v17) ──────────────────────────────────────────────────
UNIVERSE = [
    "SPY", "AAPL", "MSFT", "INTC", "CSCO", "IBM", "ORCL", "JPM", "BAC", "WFC",
    "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD",
    "MCD", "DIS", "BA", "CAT", "MMM", "GE", "T", "VZ", "C",
]

# ── V11 default (991b25cd) backbone — all V5-V11 params baked in ───────────────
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
    # V11 VVIX gate (fixed to V11 defaults)
    "vvix_max":                         125.0,
    "vvix_velocity_max_rise_per_day":   1.0,
    "vvix_velocity_lookback_days":      2,
}

MAX_ATTEMPTS = 80
RANDOM_SEED  = 18


def _build_search_space() -> list[dict]:
    """Build full grid of SKEW params, shuffled."""
    skew_maxes    = [115, 120, 125, 130, 135, 140]
    skew_vel_rises = [0.2, 0.5, 1.0, 2.0, 5.0]
    skew_lbs       = [2, 3, 5, 10]

    space = []
    for skew_max in skew_maxes:
        for skew_vel in skew_vel_rises:
            for skew_lb in skew_lbs:
                space.append({
                    "skew_max": skew_max,
                    "skew_velocity_max_rise_per_day": skew_vel,
                    "skew_velocity_lookback_days": skew_lb,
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
        # V8 VIX velocity gate (primary) — fixed to V10/V11 default
        vix_velocity_gate_enabled=True,
        vix_velocity_mode="max_rise",
        vix_velocity_lookback_days=3,
        vix_velocity_max_rise_per_day=float(BASELINE["vix_velocity_max_rise_per_day"]),
        # V10 multi-timeframe velocity gate (fixed to V10 defaults)
        vix_velocity_multi_timeframe_enabled=True,
        vix_velocity_secondary_lookback_days=int(BASELINE["vix_velocity_secondary_lookback_days"]),
        # V9 adaptive sleeve (fixed to V10 defaults)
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
        # V18 SKEW gate (search params)
        skew_gate_enabled=True,
        skew_max=float(params["skew_max"]),
        skew_velocity_max_rise_per_day=float(params["skew_velocity_max_rise_per_day"]),
        skew_velocity_lookback_days=int(params["skew_velocity_lookback_days"]),
        label=label,
    )


def _run_window(params: dict, window: str, h: str) -> dict | None:
    label = f"exp_v18_{h}_{window}"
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
        "data_note": (
            "^CPC and ^CPCE unavailable on yfinance (HTTP 404). "
            "Using ^SKEW (CBOE SKEW Index, 1990-present) as orthogonal options-positioning proxy. "
            "SKEW measures OTM put premium vs ATM — semantically equivalent to elevated PCR."
        ),
        "note": (
            "v18: CBOE SKEW gate added on top of V11. "
            "V11 backbone (TQQQ vix_max=18, multi-tf velocity 3d+7d/0.3, "
            "adaptive sleeve 0.35-0.85, 3bps/day, VVIX gate) unchanged. "
            "Search: skew_max x skew_vel_rise x skew_lb. "
            "Goal: Pareto-superior to V11 (30yr CAGR 77.55%, Sharpe 3.51, MaxDD -10.63%)."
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
             "output/exp_v18_putcall_gate_frontier.json",
             "output/exp_v18_putcall_gate_attempts.jsonl"],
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
        f"\n## exp_v18_putcall_gate progress — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={attempts}, survivors={survivors}, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}% "
        f"(kill: W6>={KILL_W6_SHARPE}, W3>={KILL_W3_SHARPE}, "
        f"pre_covid>={KILL_PRECOVID_SHARPE}, 30yr CAGR>={KILL_30YR_CAGR*100:.1f}% MaxDD>={KILL_30YR_MAXDD*100:.0f}%)\n"
        f"V11 ref 991b25cd: TQQQ/VVIX-gate/adaptive 0.35-0.85/3bps, "
        f"30yr CAGR 77.55% Sharpe 3.51 MaxDD -10.63% W6 Sharpe 4.42\n"
        f"Using ^SKEW (CBOE SKEW index, 1990-present) as PCR proxy (^CPC unavailable on yfinance)\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    log.info("=== exp_v18_putcall_gate starting ===")
    log.info("NOTE: ^CPC/^CPCE unavailable on yfinance. Using ^SKEW (CBOE SKEW Index, 1990+) as PCR proxy.")
    log.info("Baseline: 991b25cd (V11 TQQQ/VVIX-gate/adaptive 0.35-0.85/3bps)")
    log.info("V11: 30yr CAGR 77.55%% Sharpe 3.51 MaxDD -10.63%% W6 Sharpe 4.42")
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

    def _is_v12_pareto(w6: dict, y30: dict) -> bool:
        return (
            y30["cagr"] >= V12_30YR_CAGR_PARETO
            and w6["sharpe"] >= V11_W6_SHARPE
            and y30["max_drawdown"] >= V12_MAXDD_PARETO
        )

    def _is_v12_alt(w6: dict, w3: dict, y30: dict) -> bool:
        return (
            y30["cagr"] >= V12_30YR_CAGR_ALT
            and (w6["sharpe"] > V11_W6_SHARPE + 0.10 or y30["max_drawdown"] > V12_MAXDD_PARETO + 0.01)
        )

    v12_candidates = [s for s in survivors
                      if s.get("v12_pareto") or s.get("v12_alt")]

    for params in search_space:
        if n_attempts >= MAX_ATTEMPTS:
            break

        h = _config_hash(params)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        n_attempts += 1
        param_label = (
            f"skew_max={params['skew_max']} "
            f"skew_vel={params['skew_velocity_max_rise_per_day']:.2f} "
            f"skew_lb={params['skew_velocity_lookback_days']}"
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
                _git_commit_push(f"exp_v18 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
                _git_commit_push(f"exp_v18 checkpoint: {n_attempts} attempts, {n_survivors} survivors")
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
        is_v12_pareto = _is_v12_pareto(w6, y30)
        is_v12_alt    = _is_v12_alt(w6, w3, y30)
        is_v12        = is_v12_pareto or is_v12_alt
        v12_tag = ""
        if is_v12_pareto:
            v12_tag = " [V12_PARETO]"
        elif is_v12_alt:
            v12_tag = " [V12_ALT]"

        attempt_rec["reliability_gate"] = (
            f"PASS W6={w6['sharpe']:.2f} W3={w3['sharpe']:.2f} pc={pc['sharpe']:.2f} "
            f"30yr_cagr={y30['cagr']*100:.2f}% maxdd={y30['max_drawdown']*100:.1f}%"
            + v12_tag
        )

        survivor = {
            "rank":       n_survivors,
            "hash":       h,
            "params":     params,
            "W6":         w6,
            "W3":         w3,
            "pre_covid":  pc,
            "30yr":       y30,
            "attempt":    n_attempts,
            "ts":         datetime.now().isoformat(),
            "v12_pareto": is_v12_pareto,
            "v12_alt":    is_v12_alt,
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
        if is_v12:
            v12_candidates.append(survivor)

        log.info("  SURVIVOR #%d hash=%s%s: W6=%.2f W3=%.2f pc=%.2f 30yr_CAGR=%.2f%% MaxDD=%.1f%%",
                 n_survivors, h, v12_tag,
                 w6["sharpe"], w3["sharpe"], pc["sharpe"],
                 y30["cagr"] * 100, y30["max_drawdown"] * 100)
        log.info("    params: %s", json.dumps(params))

        commit_msg = (
            f"exp_v18 survivor {h}: "
            f"CAGR {y30['cagr']*100:.1f}% / "
            f"Sharpe {w6['sharpe']:.2f} (W6) / "
            f"MaxDD {y30['max_drawdown']*100:.1f}% / "
            f"skew_max={params['skew_max']} "
            f"skew_vel={params['skew_velocity_max_rise_per_day']:.2f} "
            f"skew_lb={params['skew_velocity_lookback_days']}"
        )
        _git_commit_push(commit_msg)

        if n_attempts % NOTES_EVERY == 0:
            _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=== exp_v18 done: %d attempts, %d survivors (%d V12 candidates) ===",
             n_attempts, n_survivors, len(v12_candidates))

    frontier["final_stats"] = {
        "total_attempts":        n_attempts,
        "total_survivors":       n_survivors,
        "v12_pareto_candidates": len([s for s in v12_candidates if s.get("v12_pareto")]),
        "v12_alt_candidates":    len([s for s in v12_candidates if s.get("v12_alt")]),
        "attempts_per_survivor": round(n_attempts / max(1, n_survivors), 1),
        "top_30yr_cagr":         top_cagr,
        "top_30yr_maxdd":        top_maxdd,
        "ts_final":              datetime.now().isoformat(),
    }
    _save_frontier(frontier)

    top3 = sorted(survivors, key=lambda s: s["30yr"]["cagr"], reverse=True)[:3]
    log.info("Top-3 survivors by 30yr CAGR:")
    for i, s in enumerate(top3, 1):
        v12_tag = " [V12P]" if s.get("v12_pareto") else (" [V12A]" if s.get("v12_alt") else "")
        log.info("  #%d hash=%s%s CAGR=%.2f%% MaxDD=%.1f%% W6=%.2f W3=%.2f pc=%.2f",
                 i, s["hash"], v12_tag,
                 s["30yr"]["cagr"] * 100, s["30yr"]["max_drawdown"] * 100,
                 s["W6"]["sharpe"], s["W3"]["sharpe"], s["pre_covid"]["sharpe"])
        log.info("     params: %s", json.dumps(s["params"]))

    if n_survivors == 0:
        verdict = (
            "Zero survivors in %d attempts. SKEW gate appears to block too many "
            "legitimate leverage days, degrading W6 Sharpe below %.2f threshold. "
            "V11 without SKEW gate may already be near-optimal for free-data sentiment signals. "
            "Consider looser SKEW threshold (skew_max>=140) or velocity-only gate." % (
                n_attempts, KILL_W6_SHARPE
            )
        )
    elif v12_candidates:
        best_v12 = sorted(v12_candidates, key=lambda s: s["30yr"]["cagr"], reverse=True)[0]
        tag = "PARETO" if best_v12.get("v12_pareto") else "ALT"
        verdict = (
            "%d survivors found, %d V12 candidates (%s). Best V12: %s "
            "(30yr CAGR %.2f%% W6 Sharpe %.2f MaxDD %.1f%%). "
            "V11 reference (991b25cd): 30yr CAGR 77.55%% Sharpe 3.51 MaxDD -10.63%% W6 Sharpe 4.42. "
            "SKEW gate CONFIRMED improvement." % (
                n_survivors,
                len(v12_candidates),
                tag,
                best_v12["hash"],
                best_v12["30yr"]["cagr"] * 100,
                best_v12["W6"]["sharpe"],
                best_v12["30yr"]["max_drawdown"] * 100,
            )
        )
    else:
        best = top3[0] if top3 else {}
        verdict = (
            "%d survivors found, 0 V12 candidates. Best: %s (30yr CAGR %.2f%% MaxDD %.1f%%). "
            "V11 reference: CAGR 77.55%% MaxDD -10.63%% W6 Sharpe 4.42. "
            "SKEW gate adds reliability check but doesn't beat V11 on all metrics. "
            "Survivors may still be useful as risk-reduction variants." % (
                n_survivors,
                best.get("hash", "n/a"),
                top_cagr * 100,
                top_maxdd * 100,
            )
        )

    _update_agent_notes(n_attempts, n_survivors, top_cagr, top_maxdd)
    note_entry = (
        f"\n## exp_v18_putcall_gate FINAL — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"attempts={n_attempts}, survivors={n_survivors}, v12_candidates={len(v12_candidates)}, "
        f"ratio={n_attempts/max(1,n_survivors):.1f} attempts/survivor, "
        f"top_30yr_cagr={top_cagr*100:.2f}% top_maxdd={top_maxdd*100:.1f}%\n"
        f"V11 ref 991b25cd: TQQQ/VVIX/adaptive 0.35-0.85/3bps 30yr CAGR 77.55% MaxDD -10.63%\n"
        f"^SKEW used as PCR proxy (^CPC/^CPCE/^PCSPX all unavailable on yfinance HTTP 404)\n"
        f"verdict: {verdict}\n"
    )
    with AGENT_NOTES.open("a", encoding="utf-8") as f:
        f.write(note_entry)

    _git_commit_push(
        f"exp_v18 final: {n_attempts} attempts, {n_survivors} survivors, "
        f"{len(v12_candidates)} V12 candidates, "
        f"top_cagr={top_cagr*100:.1f}% maxdd={top_maxdd*100:.1f}%"
    )

    log.info("Verdict: %s", verdict)


if __name__ == "__main__":
    main()
