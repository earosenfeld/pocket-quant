"""
Trailing stop levels for held positions.

Converts "should I sell PLTR?" from a vague question into a concrete price:
  - Track peak price (since purchase if cost basis known, else 90-day peak)
  - Suggest stop at peak x (1 - trail_pct)
  - Trail percentage scales with daily volatility - high-vol stocks need wider trails
    or you'll get stopped out by normal noise

Three trail flavors:
  - TIGHT  (10-12%): low-vol broad ETFs / quality dividend stocks
  - NORMAL (15-18%): mega-cap tech, blue chips
  - WIDE   (22-28%): high-vol speculative growth, emerging markets

VIX-conditional width (exp15, promoted 2026-05-14):
  - HIGH_VOL (VIX > 22): multiply base width by 1.25 (wider stops, less whipsaw)
  - LOW_VOL  (VIX < 15): multiply base width by 0.70 (tighter stops, protect gains)
  - NORMAL   (15 <= VIX <= 22): multiplier 1.00 (unchanged)

Re-entry tracking (exp15): when a stop is TRIGGERED and the ticker recovers 5%+
within 30 trading days of the low, flag RE_ENTRY_OK with a 2.0x size multiplier
hint for the next BUY signal. State persists in output/trailing_stops_reentry.json.

Stop width methods:
  - vol_tier (default): bucketed trail based on annualized daily vol (10-30%)
  - atr: 14-day Average True Range × 2.5 / current_price, adapts faster to intraday
    range changes. Both methods apply VIX-conditional widening and clamp to [5%, 25%].

Output: per-held-ticker dict with peak, stop, distance, status, and comparison fields
width_pct_vol / width_pct_atr / width_pct_used / method for longitudinal comparison.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"

# --- VIX regime thresholds and multipliers (exp15 calibration) ---
VIX_HIGH_THRESHOLD = 22.0
VIX_LOW_THRESHOLD = 15.0
VIX_MULTIPLIER_HIGH = 1.25   # widen in high-vol regime
VIX_MULTIPLIER_LOW = 0.70    # tighten in low-vol regime
VIX_MULTIPLIER_NORMAL = 1.00

# --- Re-entry parameters (exp15 calibration) ---
REENTRY_RECOVERY_PCT = 0.05   # 5% recovery from low triggers re-entry flag
REENTRY_WINDOW_DAYS = 30      # 30 trading days window
REENTRY_SIZE_MULT = 2.00      # size multiplier hint on next BUY

REENTRY_STATE_FILE = OUTPUT_DIR / "trailing_stops_reentry.json"


@dataclass
class TrailingStop:
    ticker: str
    current_price: float
    peak_price: float
    peak_date: str
    suggested_stop: float
    trail_pct: float
    distance_to_stop_pct: float    # how far above stop we are now
    status: str                    # SAFE / WATCH / TRIGGERED
    reason: str
    daily_vol_pct: float
    vix_regime: str = "NORMAL"     # LOW_VOL / NORMAL / HIGH_VOL
    vix_multiplier: float = 1.0
    reentry_ok: bool = False       # True if re-entry conditions met
    reentry_size_mult: float = 1.0 # size multiplier hint when re-entry_ok
    # Stop width comparison fields (populated regardless of active method)
    width_pct_vol: float = 0.0          # vol-tier width before VIX adjustment
    width_pct_atr: Optional[float] = None  # ATR-based width (None if insufficient history)
    width_pct_used: float = 0.0         # actual width applied (post-VIX adjustment)
    method: str = "vol_tier"            # "vol_tier" or "atr"


def compute_vix_regime(vix_value: float) -> tuple[str, float]:
    """Return (regime_name, multiplier) for the given VIX level.

    HIGH_VOL (VIX > 22): widen stops to reduce whipsaw
    LOW_VOL  (VIX < 15): tighten stops to protect gains
    NORMAL   otherwise : no adjustment
    """
    if vix_value > VIX_HIGH_THRESHOLD:
        return "HIGH_VOL", VIX_MULTIPLIER_HIGH
    if vix_value < VIX_LOW_THRESHOLD:
        return "LOW_VOL", VIX_MULTIPLIER_LOW
    return "NORMAL", VIX_MULTIPLIER_NORMAL


def _fetch_vix() -> float:
    """Fetch current VIX from yfinance. Returns 20.0 on failure (NORMAL regime)."""
    try:
        import yfinance as yf
        vix_hist = yf.Ticker("^VIX").history(period="5d")
        if vix_hist is not None and not vix_hist.empty:
            return float(vix_hist["Close"].iloc[-1])
    except Exception as e:
        logger.debug("VIX fetch failed, defaulting to 20.0: %s", e)
    return 20.0


def _trail_for_volatility(daily_vol_pct: float) -> float:
    """Pick trail % based on daily volatility. Higher vol = wider trail."""
    if daily_vol_pct < 1.0:
        return 0.10   # TIGHT - broad ETFs, defensive
    if daily_vol_pct < 1.8:
        return 0.13   # TIGHT-NORMAL
    if daily_vol_pct < 2.5:
        return 0.16   # NORMAL - mega caps
    if daily_vol_pct < 3.5:
        return 0.20   # WIDER - growth
    if daily_vol_pct < 5.0:
        return 0.25   # WIDE - speculative
    return 0.30       # VERY WIDE - high-vol names like NIO, INO


def _trail_label(trail_pct: float) -> str:
    if trail_pct <= 0.12: return "TIGHT"
    if trail_pct <= 0.18: return "NORMAL"
    if trail_pct <= 0.25: return "WIDE"
    return "VERY WIDE"


# --- ATR-based stop width ---

ATR_DEFAULT_PERIOD = 14
ATR_DEFAULT_MULTIPLIER = 2.5
ATR_MIN_WIDTH_PCT = 5.0
ATR_MAX_WIDTH_PCT = 25.0


def compute_atr(price_history: pd.DataFrame, period: int = ATR_DEFAULT_PERIOD) -> Optional[float]:
    """Compute Average True Range over `period` days.

    True Range = max(high - low, |high - prev_close|, |low - prev_close|).
    ATR = simple moving average of TR over `period` days.

    Returns ATR in price units, or None if insufficient history (need period + 1 rows).
    """
    if price_history is None or len(price_history) < period + 1:
        return None

    high = price_history["High"]
    low = price_history["Low"]
    close = price_history["Close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    tr_valid = tr.dropna()
    if len(tr_valid) < period:
        return None

    return float(tr_valid.tail(period).mean())


def atr_stop_width_pct(
    price_history: pd.DataFrame,
    atr_multiplier: float = ATR_DEFAULT_MULTIPLIER,
    vix_value: float = 20.0,
) -> Optional[float]:
    """Compute ATR-based trailing stop width as % of current price.

    width = (atr_multiplier × ATR) / current_price × 100
    Applies VIX-conditional widening (exp15) and clamps to [5%, 25%].
    Returns None if ATR cannot be computed (insufficient history).
    """
    atr = compute_atr(price_history)
    if atr is None:
        return None

    current_price = float(price_history["Close"].iloc[-1])
    if current_price <= 0:
        return None

    _, vix_mult = compute_vix_regime(vix_value)
    raw_pct = (atr_multiplier * atr) / current_price * 100
    width_pct = raw_pct * vix_mult

    return float(max(ATR_MIN_WIDTH_PCT, min(ATR_MAX_WIDTH_PCT, width_pct)))


def _load_reentry_state() -> dict:
    """Load persisted re-entry tracking state. Returns empty dict on missing/corrupt."""
    try:
        if REENTRY_STATE_FILE.exists():
            with open(REENTRY_STATE_FILE) as f:
                return json.load(f)
    except Exception as e:
        logger.debug("reentry state load failed: %s", e)
    return {}


def _save_reentry_state(state: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REENTRY_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def _update_reentry(
    ticker: str,
    status: str,
    current_price: float,
    state: dict,
    today: str,
    close_series: pd.Series,
) -> tuple[bool, float]:
    """Update re-entry state machine. Returns (reentry_ok, size_mult)."""
    entry = state.get(ticker, {})

    if status == "TRIGGERED":
        if not entry.get("triggered_date"):
            # New trigger — record it and the initial low
            entry = {
                "triggered_date": today,
                "low_water": current_price,
                "reentry_ok": False,
            }
        else:
            # Update low-water mark
            entry["low_water"] = min(entry["low_water"], current_price)
        state[ticker] = entry
        return False, 1.0

    # Not triggered — check if we had a prior trigger within the window
    if not entry.get("triggered_date"):
        return False, 1.0

    triggered_date = datetime.strptime(entry["triggered_date"], "%Y-%m-%d")
    days_since = (datetime.strptime(today, "%Y-%m-%d") - triggered_date).days

    if days_since > REENTRY_WINDOW_DAYS * 1.5:  # ~45 cal days for 30 trading days
        # Window expired — clear state
        state.pop(ticker, None)
        return False, 1.0

    low_water = entry.get("low_water", current_price)
    if low_water > 0 and current_price >= low_water * (1 + REENTRY_RECOVERY_PCT):
        # Recovery threshold met
        entry["reentry_ok"] = True
        state[ticker] = entry
        return True, REENTRY_SIZE_MULT

    state[ticker] = entry
    return False, 1.0


def compute_trailing_stops(
    universe: dict,
    vix_override: Optional[float] = None,
    stop_width_method: str = "vol_tier",
) -> list[TrailingStop]:
    """Compute trailing stop info for every held position.

    Args:
        universe: parsed universe.yaml dict
        vix_override: if provided, use this VIX value instead of fetching live
                      (useful for testing; pass 1.0 to get neutral multipliers)
        stop_width_method: "vol_tier" (default) or "atr". Controls which width
                           drives the stop price. Both widths are always computed
                           and stored in the output for comparison.
    """
    from data_pipeline import fetch_ohlcv

    vix_value = vix_override if vix_override is not None else _fetch_vix()
    vix_regime, vix_mult = compute_vix_regime(vix_value)

    held_with_account = []
    cost_basis = universe.get("cost_basis") or {}
    for acct_key, acct in universe.get("accounts", {}).items():
        for ticker in acct.get("current_holdings", []):
            held_with_account.append((ticker, acct_key))

    end = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=400)).strftime("%Y-%m-%d")

    reentry_state = _load_reentry_state()

    out: list[TrailingStop] = []
    seen = set()
    for ticker, acct_key in held_with_account:
        if ticker in seen:
            continue
        seen.add(ticker)
        try:
            df = fetch_ohlcv(ticker, start, end)
            if df is None or df.empty or len(df) < 30:
                continue
            close = df["Close"].squeeze()
            current = float(close.iloc[-1])

            # Peak: if we have purchase date, use peak since then; else 90d peak
            cb = cost_basis.get(ticker)
            if cb and cb.get("purchase_date"):
                try:
                    purchase = datetime.strptime(cb["purchase_date"], "%Y-%m-%d")
                    since_purchase = close[close.index >= pd.Timestamp(purchase)]
                    if len(since_purchase) >= 5:
                        peak_idx = since_purchase.idxmax()
                        peak_price = float(since_purchase.max())
                        peak_date = peak_idx.strftime("%Y-%m-%d") if hasattr(peak_idx, "strftime") else str(peak_idx)[:10]
                    else:
                        peak_price = current
                        peak_date = end
                except Exception:
                    peak_idx = close.iloc[-90:].idxmax()
                    peak_price = float(close.iloc[-90:].max())
                    peak_date = peak_idx.strftime("%Y-%m-%d") if hasattr(peak_idx, "strftime") else str(peak_idx)[:10]
            else:
                lookback = close.iloc[-min(90, len(close)):]
                peak_idx = lookback.idxmax()
                peak_price = float(lookback.max())
                peak_date = peak_idx.strftime("%Y-%m-%d") if hasattr(peak_idx, "strftime") else str(peak_idx)[:10]

            # Volatility-based trail width
            returns = close.pct_change().dropna().tail(30)
            daily_vol = float(returns.std() * 100) if len(returns) >= 5 else 2.5

            base_trail_vol = _trail_for_volatility(daily_vol)
            vol_width_pct = base_trail_vol * 100  # store as % for output

            # ATR-based trail width (always computed for comparison output)
            atr_width_pct_val = atr_stop_width_pct(df, vix_value=vix_value)

            # Pick active width based on configured method
            if stop_width_method == "atr" and atr_width_pct_val is not None:
                active_width_frac = atr_width_pct_val / 100.0
                active_method = "atr"
            else:
                active_width_frac = min(base_trail_vol * vix_mult, 0.50)
                active_method = "vol_tier"

            trail_pct = active_width_frac
            stop = peak_price * (1 - trail_pct)
            dist_pct = (current - stop) / stop * 100 if stop > 0 else 0.0

            if current <= stop:
                status = "TRIGGERED"
                reason = f"At/below trailing stop - {_trail_label(base_trail)} trail breached (VIX:{vix_regime})."
            elif dist_pct < 3:
                status = "WATCH"
                reason = f"Within 3% of {_trail_label(base_trail).lower()} trailing stop. Plan exit (VIX:{vix_regime})."
            else:
                status = "SAFE"
                reason = f"{dist_pct:.1f}% above stop ({_trail_label(base_trail).lower()} trail, VIX:{vix_regime})."

            reentry_ok, size_mult = _update_reentry(
                ticker, status, current, reentry_state, end, close
            )

            out.append(TrailingStop(
                ticker=ticker,
                current_price=round(current, 2),
                peak_price=round(peak_price, 2),
                peak_date=peak_date,
                suggested_stop=round(stop, 2),
                trail_pct=round(trail_pct * 100, 1),
                distance_to_stop_pct=round(dist_pct, 2),
                status=status,
                reason=reason,
                daily_vol_pct=round(daily_vol, 2),
                vix_regime=vix_regime,
                vix_multiplier=round(vix_mult, 2),
                reentry_ok=reentry_ok,
                reentry_size_mult=size_mult,
                width_pct_vol=round(vol_width_pct * vix_mult, 1),
                width_pct_atr=round(atr_width_pct_val, 1) if atr_width_pct_val is not None else None,
                width_pct_used=round(trail_pct * 100, 1),
                method=active_method,
            ))
        except Exception as e:
            logger.debug("trailing stop failed for %s: %s", ticker, e)
            continue

    _save_reentry_state(reentry_state)

    severity_order = {"TRIGGERED": 0, "WATCH": 1, "SAFE": 2}
    out.sort(key=lambda t: (severity_order.get(t.status, 9), t.distance_to_stop_pct))
    return out


if __name__ == "__main__":
    import sys, json
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import yaml
    with open("universe.yaml") as f:
        universe = yaml.safe_load(f)

    stops = compute_trailing_stops(universe)
    print()
    print("=" * 90)
    print(f"TRAILING STOPS -- {len(stops)} held positions")
    print("=" * 90)
    print(f"{'Ticker':<8}{'Now':<10}{'Peak':<10}{'Stop':<10}{'Dist':<8}{'Used%':<8}{'Vol%':<8}{'ATR%':<8}{'Vol/d':<8}{'VIX Rg':<10}{'Method':<10}{'Status'}")
    for t in stops:
        reentry_note = " [RE-ENTRY OK]" if t.reentry_ok else ""
        atr_str = f"{t.width_pct_atr:.1f}%" if t.width_pct_atr is not None else "n/a"
        print(f"{t.ticker:<8}${t.current_price:<9.2f}${t.peak_price:<9.2f}${t.suggested_stop:<9.2f}"
              f"{t.distance_to_stop_pct:+5.1f}%  {t.width_pct_used:>4.1f}%  {t.width_pct_vol:>4.1f}%  "
              f"{atr_str:<8}{t.daily_vol_pct:.1f}%   {t.vix_regime:<10}{t.method:<10}{t.status}{reentry_note}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "trailing_stops.json", "w") as f:
        json.dump([asdict(t) for t in stops], f, indent=2)
