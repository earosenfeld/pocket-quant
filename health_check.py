"""
Platform health check — runs on dashboard load.

Asserts the system's data integrity and uncertainty BEFORE you act on its
recommendations. Returns a list of issues with severity, so the dashboard
can surface them in a top banner.

This is the answer to "is the system telling me wrong things?" — every
session we've had has revealed at least one silent inconsistency
(stale prices, broken account map, conflicting cost basis). One health
check beats five lint passes.

Severity levels:
  CRITICAL — system is making decisions on bad data, do not trade
  WARNING  — drift detected, verify before acting
  INFO     — diagnostic, not blocking

Returns: list[dict] with keys {severity, category, message, fix_hint}
"""

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "output"


def _issue(severity: str, category: str, message: str, fix_hint: str = "") -> dict:
    return {
        "severity": severity,
        "category": category,
        "message": message,
        "fix_hint": fix_hint,
    }


# ── Account map vs. Schwab live ──────────────────────────────────────────────
def check_account_map() -> list[dict]:
    """Verify universe.yaml::schwab_account_map hashes match current Schwab pull."""
    issues = []
    try:
        uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
        mapped = uni.get("schwab_account_map") or {}
    except Exception as e:
        return [_issue("CRITICAL", "config", f"universe.yaml unreadable: {e}",
                       "Check file syntax")]

    if not mapped:
        return [_issue("WARNING", "config", "schwab_account_map is empty",
                       "Run python schwab_client.py --map")]

    try:
        from schwab_client import get_schwab_holdings
        live = get_schwab_holdings()
    except Exception as e:
        return [_issue("INFO", "schwab", f"Cannot verify account map (Schwab unavailable): {e}")]

    live_hashes = set(live.keys())
    mapped_hashes = set(mapped.values())

    # Hashes in map but not in Schwab → stale (closed account?)
    stale = mapped_hashes - live_hashes
    for label, h in mapped.items():
        if h in stale:
            issues.append(_issue(
                "WARNING", "account_map",
                f"Mapped {label} → hash {h[:8]}… not present in live Schwab pull",
                "Account may be closed; remove from universe.yaml::schwab_account_map"
            ))

    # Hashes in Schwab but unmapped → unlabeled accounts
    unmapped = live_hashes - mapped_hashes
    for h in unmapped:
        info = live.get(h, {})
        acct_num = info.get("account_number", "?")
        if info.get("total_value", 0) > 1.0:    # ignore $0 closed accounts
            issues.append(_issue(
                "WARNING", "account_map",
                f"Schwab account ...{acct_num[-3:]} (${info.get('total_value', 0):,.0f}) is unmapped",
                f"Add to universe.yaml::schwab_account_map with descriptive label"
            ))
    return issues


# ── Cost basis: yaml vs Schwab live ──────────────────────────────────────────
def check_cost_basis_drift() -> list[dict]:
    """Compare universe.yaml::cost_basis against live Schwab quantities."""
    issues = []
    try:
        uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
        yaml_cb = uni.get("cost_basis") or {}
    except Exception:
        return []
    if not yaml_cb:
        return []

    try:
        from schwab_client import get_schwab_holdings
        live = get_schwab_holdings()
    except Exception:
        return []

    live_qty: dict[str, float] = {}
    for h, info in live.items():
        for tk, qty in (info.get("positions") or {}).items():
            live_qty[tk] = live_qty.get(tk, 0) + float(qty)

    for tk, entry in yaml_cb.items():
        if not isinstance(entry, dict):
            continue
        yaml_q = float(entry.get("shares", 0) or 0)
        live_q = live_qty.get(tk, 0)
        if abs(yaml_q - live_q) > 0.01:
            if live_q == 0:
                issues.append(_issue(
                    "WARNING", "cost_basis",
                    f"{tk}: universe.yaml has {yaml_q} sh, Schwab shows 0 (sold?)",
                    f"Click 'Sync cost basis from Schwab' in sidebar"
                ))
            else:
                issues.append(_issue(
                    "INFO", "cost_basis",
                    f"{tk}: universe.yaml {yaml_q} sh vs Schwab {live_q} sh",
                    f"Click 'Sync cost basis from Schwab' in sidebar"
                ))
    return issues


# ── Data freshness ───────────────────────────────────────────────────────────
def check_data_freshness() -> list[dict]:
    """Ensure key data caches are fresh enough to trust."""
    issues = []
    now = time.time()
    checks = [
        ("signal pipeline", list(OUTPUT_DIR.glob("signals_*.json")), 36, "WARNING"),
        ("13F institutional", [OUTPUT_DIR / "institutional_cache.json"], 24*7, "INFO"),
        ("congressional", [OUTPUT_DIR / "political_quiver.json"], 36, "INFO"),
        ("earnings calendar", [OUTPUT_DIR / "earnings_calendar.json"], 48, "INFO"),
        ("drawdown alerts", [OUTPUT_DIR / "drawdown_cache.json"], 12, "INFO"),
        ("trailing stops", [OUTPUT_DIR / "trailing_stops.json"], 12, "INFO"),
    ]
    for name, paths, hours_max, severity in checks:
        files = [p for p in paths if p.exists()]
        if not files:
            issues.append(_issue(
                severity, "freshness",
                f"{name}: no cache file found",
                f"Click 'Refresh Signals' or 'Sync all global data'"
            ))
            continue
        latest = max(files, key=lambda p: p.stat().st_mtime)
        age_h = (now - latest.stat().st_mtime) / 3600
        if age_h > hours_max:
            issues.append(_issue(
                severity, "freshness",
                f"{name}: {age_h:.0f}h old (max {hours_max}h)",
                f"Refresh the relevant pipeline before relying on signals"
            ))
    return issues


# ── Conviction-hold consistency ──────────────────────────────────────────────
def check_conviction_consistency() -> list[dict]:
    """Conviction-hold list must match across notifier.py + universe.yaml."""
    issues = []
    try:
        from notifier import CONVICTION_HOLDS
        notifier_keys = set(CONVICTION_HOLDS.keys())
    except Exception:
        return []
    try:
        uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
        yaml_keys = set((uni.get("conviction_holds") or {}).keys())
    except Exception:
        yaml_keys = set()

    if yaml_keys and notifier_keys != yaml_keys:
        issues.append(_issue(
            "WARNING", "config",
            f"conviction_holds drift: notifier.py={notifier_keys} vs universe.yaml={yaml_keys}",
            "notifier.py reloads from universe.yaml — restart dashboard to refresh"
        ))
    elif not yaml_keys:
        issues.append(_issue(
            "WARNING", "config",
            f"conviction_holds missing from universe.yaml (only in notifier fallback)",
            "Add a top-level `conviction_holds:` block to universe.yaml per STRATEGY.md Section 7"
        ))
    return issues


# ── Active thesis sanity ─────────────────────────────────────────────────────
def check_thesis_invalidation() -> list[dict]:
    """If a thesis is declared in universe.yaml::crash_thesis, check its triggers."""
    issues = []
    try:
        uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
        thesis = uni.get("crash_thesis") or {}
    except Exception:
        return []
    if not thesis:
        return []

    try:
        from trigger_alerts import _load_state
        state = _load_state()
    except Exception:
        return []

    wti = state.get("wti_current")
    name = thesis.get("name", "current thesis")

    if wti is not None and wti < 80:
        issues.append(_issue(
            "WARNING", "thesis",
            f"{name} hedges energy on WTI > $80, but WTI is now ${wti:.2f}",
            "Review thesis — stagflation regime weakening"
        ))
    return issues


# ── Position cap breach detection (Section 6 of STRATEGY.md) ────────────────
def check_position_caps() -> list[dict]:
    """Compare every live position against caps from universe.yaml::position_caps."""
    issues = []
    try:
        uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
        caps = uni.get("position_caps") or {}
        holds = uni.get("conviction_holds") or {}
    except Exception:
        return []
    if not caps:
        return []

    try:
        from schwab_client import get_schwab_holdings
        live = get_schwab_holdings()
    except Exception:
        return []

    portfolio_total = 0.0
    mv_by_ticker: dict[str, float] = {}
    for h, info in live.items():
        portfolio_total += float(info.get("total_value", 0) or 0)
        for tk, cb in (info.get("cost_basis") or {}).items():
            mv_by_ticker[tk] = mv_by_ticker.get(tk, 0) + float(cb.get("market_value", 0) or 0)

    if portfolio_total <= 0:
        return []

    tier_to_cap_key = {
        "approved": "approved_conviction",
        "speculative": "speculative_conviction",
        "moonshot": "moonshot",
    }

    for tk, mv in mv_by_ticker.items():
        pct = mv / portfolio_total
        # Determine cap for this ticker
        if tk in holds:
            tier = holds[tk].get("tier", "approved")
            cap_key = tier_to_cap_key.get(tier, "approved_conviction")
            cap = caps.get(cap_key, 0.10)
            label = f"conviction-{tier}"
        else:
            cap = caps.get("normal_single_stock", 0.08)
            label = "normal"

        if pct > cap:
            severity = "WARNING" if (pct - cap) > 0.02 else "INFO"
            issues.append(_issue(
                severity, "position_cap",
                f"{tk} at {pct:.1%} of portfolio (cap {cap:.0%}, {label})",
                f"Trim ~${(pct-cap)*portfolio_total:,.0f} to bring back to cap"
            ))
    return issues


# ── Plan execution status (recon: did orders actually go in?) ────────────────
def check_plan_execution() -> list[dict]:
    """Diff TOMORROW_PLAN.md against open/filled Schwab orders."""
    issues = []
    plan_path = ROOT / "TOMORROW_PLAN.md"
    if not plan_path.exists():
        return []
    try:
        from schwab_client import get_order_history
        orders = get_order_history()
    except Exception:
        return []

    # Heuristic: count open + filled orders submitted in last 36h. If plan
    # exists and was updated in last 7d but no orders submitted, flag it.
    plan_age_h = (time.time() - plan_path.stat().st_mtime) / 3600
    cutoff = datetime.now() - timedelta(hours=36)
    recent = []
    for o in orders[-50:]:
        ts = o.get("created_at") or o.get("entered_time") or ""
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None
        except Exception:
            dt = None
        if dt and dt.replace(tzinfo=None) >= cutoff:
            recent.append(o)

    if plan_age_h < 24*7 and not recent:
        issues.append(_issue(
            "INFO", "execution",
            f"TOMORROW_PLAN.md updated {plan_age_h:.0f}h ago, no Schwab orders in last 36h",
            "Verify plan execution status manually"
        ))
    return issues


# ── Public entry ─────────────────────────────────────────────────────────────
def run_all_checks() -> list[dict]:
    """Run every check; collect issues; sort by severity."""
    all_issues: list[dict] = []
    for fn in (check_account_map,
               check_cost_basis_drift,
               check_data_freshness,
               check_conviction_consistency,
               check_thesis_invalidation,
               check_position_caps,
               check_plan_execution):
        try:
            all_issues += fn()
        except Exception as e:
            logger.warning("Health check %s failed: %s", fn.__name__, e)
            all_issues.append(_issue(
                "INFO", "health_check",
                f"Check {fn.__name__} crashed: {e}",
            ))
    rank = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    all_issues.sort(key=lambda i: (rank.get(i["severity"], 3), i["category"]))
    return all_issues


def summarize(issues: list[dict]) -> str:
    """One-line summary for compact display."""
    if not issues:
        return "✅ All health checks passing"
    crit = sum(1 for i in issues if i["severity"] == "CRITICAL")
    warn = sum(1 for i in issues if i["severity"] == "WARNING")
    info = sum(1 for i in issues if i["severity"] == "INFO")
    parts = []
    if crit: parts.append(f"{crit} critical")
    if warn: parts.append(f"{warn} warning")
    if info: parts.append(f"{info} info")
    return " · ".join(parts)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    issues = run_all_checks()
    print(f"Health check: {summarize(issues)}\n")
    for i in issues:
        sev = i["severity"]
        marker = {"CRITICAL": "[!]", "WARNING": "[*]", "INFO": "[i]"}.get(sev, "·")
        print(f"  {marker} [{sev:8}] [{i['category']:12}] {i['message']}")
        if i.get("fix_hint"):
            print(f"           Fix: {i['fix_hint']}")
