"""
shadow_tracker.py — append-only live shadow log of daily strategy decisions.

Operationalizes promotion-protocol gate #5 (>=1 month live paper-tracking). Every
signal-mode run emits ONE timestamped record to output/shadow_decisions.jsonl
*at signal time*, so the live decision is captured before the close and is immune
to later revision. This is the untouched holdout the protocol reads — it is pure
observability and NEVER feeds back into any BUY/SELL gate, threshold, or band.

Audit reference: output/STRATEGY_AUDIT_2026-06-11.md T3.3.

The record is intentionally tolerant of both dict payloads (payload_dict, as
written to signals_<date>.json) and dataclass payloads (DailyPayload /
TickerSignal), mirroring how notifier.build_daily_directive coerces inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"
SHADOW_FILE = OUTPUT_DIR / "shadow_decisions.jsonl"  # legacy default; see _shadow_file()


def _shadow_file() -> Path:
    """Resolve from the *current* OUTPUT_DIR at call time (see strategy_health.py
    commit d5b9216a). A `path: Path = SHADOW_FILE` default arg is bound once at
    import/def time, so a test patching `shadow_tracker.OUTPUT_DIR` afterward would
    NOT redirect writes made via the default — callers must resolve this fresh."""
    return OUTPUT_DIR / "shadow_decisions.jsonl"

# The exact set of keys every shadow record carries (T3.3 spec).
SHADOW_RECORD_KEYS = (
    "date",
    "regime",
    "crash_score",
    "vix",
    "cash_buffer_band",
    "cash_buffer_pct",
    "n_buys",
    "n_sells",
    "buy_tickers",
    "sell_tickers",
    "inst_score_top",
    "overlay_signal_lag_days",
    "config_hash",
)

# Additive research field (NOT in SHADOW_RECORD_KEYS so existing consumers and the
# T3.3 production schema are untouched): the frozen 25/75 momentum/V5 blend's
# would-be daily behavior, logged side-by-side with the production V5 decision so
# realized-vs-expected can be compared after the gate-5 paper-track month. The V5
# side of the blend IS the production decision already captured in this record
# (buy_tickers / sell_tickers / cash_buffer_*); the momentum side is the
# blend_candidate.sleeve holdings. NEVER feeds any production gate.
BLEND_CANDIDATE_KEY = "blend_candidate"

# Additive keys for the two 2026-06-16 sprint candidates. Same contract as
# BLEND_CANDIDATE_KEY: not in SHADOW_RECORD_KEYS, never feed any gate.
BLEND_CANDIDATE_BROAD_KEY = "blend_candidate_broad"       # broad-universe 25/75
BLEND_CANDIDATE_CROSSASSET_KEY = "blend_candidate_crossasset"  # cross-asset 50/50


# ---------------------------------------------------------------------------
# Tolerant accessors (dict OR dataclass/object)
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict or an object, tolerating either shape."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Band + config helpers (mirror production, never redefine the bands here)
# ---------------------------------------------------------------------------

def _cash_buffer_band(vix: float) -> tuple[str, int]:
    """Delegate to notifier._cash_buffer_band so the shadow log mirrors the
    production graduated bands exactly. Falls back to an inline copy only if the
    import fails (keeps the log robust in stripped test environments)."""
    try:
        from notifier import _cash_buffer_band as _band
        return _band(vix)
    except Exception:
        if vix >= 30: return "[>=30]", 100
        if vix >= 22: return "[22-30]", 75
        if vix >= 18: return "[18-22]", 50
        if vix >= 14: return "[14-18]", 25
        return "[<14]", 0


# Strategy-defining knobs whose change should bump the config hash. These are the
# levers that determine what decision the pipeline makes today; if any default
# moves, the hash moves, so gate-5 reviewers can tell whether a shadow window
# spans a config change.
_STRATEGY_FIELDS = (
    "inst_supports_buy_threshold",
    "cash_buffer_mode",
    "overlay_signal_lag_days",
    "leveraged_etf_enabled",
    "trend_override_enabled",
    "per_ticker_momentum_override_enabled",
    "position_size_pct",
    "max_positions",
    "enable_composite_gate",
    "enable_ml_confirm",
    "enable_real_inst_score",
)


def _strategy_config_snapshot() -> dict:
    """Pull the strategy-defining DEFAULTS from BacktestConfig without
    instantiating it (it requires start_date/end_date/universe). Reads dataclass
    field defaults directly. Robust to import failure (returns {} → 'unknown')."""
    try:
        import dataclasses
        from strategy_backtest import BacktestConfig
        defaults = {}
        for fld in dataclasses.fields(BacktestConfig):
            if fld.name in _STRATEGY_FIELDS and fld.default is not dataclasses.MISSING:
                defaults[fld.name] = fld.default
        return defaults
    except Exception:
        return {}


def config_hash() -> str:
    snap = _strategy_config_snapshot()
    if not snap:
        return "unknown"
    blob = json.dumps(snap, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def overlay_signal_lag_days() -> int:
    snap = _strategy_config_snapshot()
    try:
        return int(snap.get("overlay_signal_lag_days", 1))
    except (TypeError, ValueError):
        return 1


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------

def _iter_signals(payload: Any) -> list:
    sigs = _get(payload, "signals", []) or []
    return list(sigs)


def _blend_candidate(momentum_sleeve: Optional[dict]) -> Optional[dict]:
    """Build the frozen 25/75 momentum/V5 blend snapshot for this record.

    Pure: takes a precomputed ``momentum_sleeve`` (the live path computes it once
    and passes it in, keeping the network fetch out of record-building) and never
    raises. Returns None if frozen_candidates is unavailable, so the rest of the
    record is unaffected (additive observability only)."""
    try:
        from frozen_candidates import blend_candidate_snapshot
        return blend_candidate_snapshot(momentum_sleeve=momentum_sleeve)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def _blend_candidate_broad(momentum_sleeve: Optional[dict]) -> Optional[dict]:
    """Build the broad-universe 25/75 blend snapshot (Candidate 2, started 2026-06-16).

    Same contract as _blend_candidate: pure, never raises, additive only."""
    try:
        from frozen_candidates import blend_candidate_broad_snapshot
        return blend_candidate_broad_snapshot(momentum_sleeve=momentum_sleeve)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def _blend_candidate_crossasset(momentum_sleeve: Optional[dict]) -> Optional[dict]:
    """Build the cross-asset 50/50 blend snapshot (Candidate 3, started 2026-06-16).

    Same contract as _blend_candidate: pure, never raises, additive only."""
    try:
        from frozen_candidates import blend_candidate_crossasset_snapshot
        return blend_candidate_crossasset_snapshot(momentum_sleeve=momentum_sleeve)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def build_shadow_record(payload: Any, config: Optional[dict] = None,
                        momentum_sleeve: Optional[dict] = None,
                        broad_momentum_sleeve: Optional[dict] = None,
                        crossasset_momentum_sleeve: Optional[dict] = None,
                        include_blend: bool = True) -> dict:
    """Build one shadow-decision record from a payload (dict OR DailyPayload).

    Pure/read-only: never mutates ``payload``. Tolerant of missing fields so a
    partially-populated payload still yields a well-formed record. ``config`` is
    accepted for forward-compat but the strategy snapshot is read from
    BacktestConfig defaults (production source of truth).

    ``momentum_sleeve``: live holdings for Candidate 1 (28-name 25/75 blend).
    ``broad_momentum_sleeve``: live holdings for Candidate 2 (80-name broad 25/75).
    ``crossasset_momentum_sleeve``: live holdings for Candidate 3 (83-name cross-asset 50/50).

    When ``include_blend`` is True the record carries additive fields for all three
    candidates (blend_candidate, blend_candidate_broad, blend_candidate_crossasset) —
    never production-keys, never fed to any gate.
    """
    mh = _get(payload, "market_health", {}) or {}
    vix = _as_float(_get(mh, "vix", 0.0), 0.0)
    crash_score = _as_float(_get(mh, "crash_risk_score", 0.0), 0.0)
    regime = _get(mh, "spy_regime", "UNKNOWN") or "UNKNOWN"

    band, band_pct = _cash_buffer_band(vix)

    buy_tickers: list[str] = []
    sell_tickers: list[str] = []
    inst_scores: list[float] = []
    for s in _iter_signals(payload):
        action = (_get(s, "signal", "") or "").upper()
        ticker = _get(s, "ticker", None)
        isc = _get(s, "inst_score", None)
        if isc is not None:
            inst_scores.append(_as_float(isc, 0.0))
        if not ticker:
            continue
        if action == "BUY":
            buy_tickers.append(ticker)
        elif action in ("SELL", "SELL_REVIEW"):
            sell_tickers.append(ticker)

    inst_score_top = round(max(inst_scores), 4) if inst_scores else None

    record = {
        "date": _get(payload, "date", None),
        "regime": regime,
        "crash_score": round(crash_score, 2),
        "vix": round(vix, 2),
        "cash_buffer_band": band,
        "cash_buffer_pct": band_pct,
        "n_buys": len(buy_tickers),
        "n_sells": len(sell_tickers),
        "buy_tickers": buy_tickers,
        "sell_tickers": sell_tickers,
        "inst_score_top": inst_score_top,
        "overlay_signal_lag_days": overlay_signal_lag_days(),
        "config_hash": config_hash(),
    }
    if include_blend:
        record[BLEND_CANDIDATE_KEY] = _blend_candidate(momentum_sleeve)
        record[BLEND_CANDIDATE_BROAD_KEY] = _blend_candidate_broad(broad_momentum_sleeve)
        record[BLEND_CANDIDATE_CROSSASSET_KEY] = _blend_candidate_crossasset(crossasset_momentum_sleeve)
    return record


# ---------------------------------------------------------------------------
# Append / load
# ---------------------------------------------------------------------------

def append_shadow_record(record: dict, path: Optional[Path] = None) -> None:
    """Append one record as a single JSON line (UTF-8). Append-only; never
    rewrites prior lines, so historical live decisions can't be revised."""
    path = Path(path) if path is not None else _shadow_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def load_shadow_records(path: Optional[Path] = None) -> list[dict]:
    """Load all shadow records (skips blank/corrupt lines)."""
    path = Path(path) if path is not None else _shadow_file()
    if not path.exists():
        return []
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def emit_shadow_record(payload: Any, config: Optional[dict] = None,
                       path: Optional[Path] = None,
                       momentum_sleeve: Optional[dict] = None,
                       broad_momentum_sleeve: Optional[dict] = None,
                       crossasset_momentum_sleeve: Optional[dict] = None,
                       include_blend: bool = True) -> dict:
    """Build + append in one call. Returns the record. Never raises into the
    caller's pipeline — observability must not break signal generation.

    ``momentum_sleeve``: Candidate 1 (28-name 25/75 blend) sleeve holdings.
    ``broad_momentum_sleeve``: Candidate 2 (80-name broad 25/75) sleeve holdings.
    ``crossasset_momentum_sleeve``: Candidate 3 (83-name cross-asset 50/50) sleeve holdings.

    All three are additive only — production keys are unchanged."""
    record = build_shadow_record(payload, config=config,
                                 momentum_sleeve=momentum_sleeve,
                                 broad_momentum_sleeve=broad_momentum_sleeve,
                                 crossasset_momentum_sleeve=crossasset_momentum_sleeve,
                                 include_blend=include_blend)
    append_shadow_record(record, path=path if path is not None else _shadow_file())
    return record
