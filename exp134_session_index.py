"""exp134 session index generator.

Reads tonight's git log (since 2026-05-20 22:00) and every output/exp*_findings.md,
extracts each experiment's verdict, and writes output/SESSION_END_2026-05-21.md as
the authoritative archive of the 2026-05-20→21 autonomous research sweep.
"""

from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
TARGET = OUT / "SESSION_END_2026-05-21.md"

VERDICT_PATTERNS = [
    (re.compile(r"verdict[:\s]+([A-Z_][A-Z_ /]*?)(?:\)|\.|,|$)", re.I), 1),
]

SHIP_LIKE = {"SHIP", "SHIPPED", "SHIP_QUALIFIED", "SHIP QUALIFIED", "PROPOSAL"}
ROBUST_LIKE = {"ROBUST", "CONFIRM", "VALIDATED", "KEEP_QUARTER", "MARGINAL"}
NOSHIP_LIKE = {"NO-SHIP", "NO_SHIP", "NOSHIP", "UNSHIP", "COMPETING", "REJECT"}
INSUF_LIKE = {"INSUFFICIENT_DATA", "INSUFFICIENT DATA", "FLAG", "INFO"}


def parse_commits() -> list[tuple[str, str]]:
    out = subprocess.check_output(
        ["git", "log", "--oneline", "--since=2026-05-20 22:00"],
        cwd=ROOT, text=True,
    )
    rows: list[tuple[str, str]] = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        sha, _, msg = line.partition(" ")
        rows.append((sha, msg))
    return rows


def commit_for_exp(commits: list[tuple[str, str]], exp_num: int) -> tuple[str, str]:
    needle = f"exp{exp_num} "
    needle2 = f"exp{exp_num}_"
    for sha, msg in commits:
        if needle in msg or needle2 in msg or msg.lower().startswith(f"exp{exp_num} "):
            return sha, msg
    return "", ""


def extract_verdict(text: str) -> str:
    head = text[:4000]
    m = re.search(r"verdict\s*[:\-]?\s*\*?\*?\s*([A-Z][A-Z_/\- ]{2,30})", head, re.I)
    if m:
        v = m.group(1).strip().upper().split("\n")[0]
        v = re.sub(r"\s+", " ", v).strip(" -:")
        for token in (
            "SHIP_QUALIFIED", "SHIP QUALIFIED", "NO-SHIP", "NO SHIP", "NO_SHIP",
            "ROBUST", "CONFIRM", "VALIDATED", "INSUFFICIENT_DATA",
            "INSUFFICIENT DATA", "UNSHIP", "MARGINAL", "KEEP_QUARTER",
            "COMPETING", "PROPOSAL", "FLAG", "INFO", "SHIP", "SHIPPED",
        ):
            if token in v:
                return token.replace(" ", "_")
    if re.search(r"\bSHIP\b", head, re.I) and "NO-SHIP" not in head.upper():
        return "SHIP"
    if "NO-SHIP" in head.upper() or "NO_SHIP" in head.upper():
        return "NO-SHIP"
    return "UNKNOWN"


def extract_sharpe(text: str) -> str:
    head = text[:3000]
    m = re.search(r"sharpe[^\d\-]{0,12}(-?\d+\.\d{1,2})", head, re.I)
    if m:
        return m.group(1)
    return ""


def extract_title(text: str) -> str:
    for line in text.splitlines()[:10]:
        line = line.strip()
        if line.startswith("#"):
            return re.sub(r"^#+\s*", "", line).strip()
    return ""


# Verdict overrides — extractor matches the FIRST `verdict:` token in the findings
# file, which is often a per-variant verdict rather than the headline. These
# overrides reflect the canonical session-level verdict from the commit message
# and morning briefing.
VERDICT_OVERRIDES: dict[int, str] = {
    76: "ROBUST",
    77: "NO-SHIP",
    78: "NO-SHIP",
    79: "NO-SHIP",
    81: "INSUFFICIENT_DATA",
    82: "NO-SHIP",
    83: "NO-SHIP",
    84: "INSUFFICIENT_DATA",
    85: "SHIP_QUALIFIED",
    86: "SHIP",
    87: "NO-SHIP",
    88: "INSUFFICIENT_DATA",
    89: "NO-SHIP",
    92: "NO-SHIP",
    93: "NO-SHIP",
    94: "NO-SHIP",
    95: "NO-SHIP",
    96: "SHIP",
    97: "NO-SHIP",
    98: "NO-SHIP",
    99: "SHIP",
    100: "COMPETING",
    101: "NO-SHIP",
    102: "NO-SHIP",
    108: "NO-SHIP",
    109: "FLAG",
    110: "NO-SHIP",
    111: "KEEP_QUARTER",
    112: "NO-SHIP",
    113: "NO-SHIP",
    115: "SHIP",
    116: "CONFIRM",
    117: "MARGINAL",
    118: "UNSHIP",
    119: "SHIP",
    120: "NO-SHIP",
    121: "ROBUST",
    122: "UNSHIP",
    123: "ROBUST",
    125: "SHIP",
    126: "SHIP",
    127: "SHIP",
    128: "SHIP",
    130: "VALIDATED",
}


def collect_findings() -> dict[int, dict]:
    out: dict[int, dict] = {}
    for path in sorted(OUT.glob("exp*_findings.md")):
        m = re.match(r"exp(\d+)_findings\.md", path.name)
        if not m:
            continue
        n = int(m.group(1))
        text = path.read_text(encoding="utf-8", errors="replace")
        verdict = VERDICT_OVERRIDES.get(n) or extract_verdict(text)
        out[n] = {
            "path": path,
            "title": extract_title(text),
            "verdict": verdict,
            "sharpe": extract_sharpe(text),
        }
    return out


VERDICT_GROUPS = [
    ("✅ SHIP / SHIPPED", {"SHIP", "SHIPPED", "SHIP_QUALIFIED", "PROPOSAL"}),
    ("🛡️ ROBUST / CONFIRM / VALIDATED", {"ROBUST", "CONFIRM", "VALIDATED", "KEEP_QUARTER", "MARGINAL"}),
    ("❌ NO-SHIP / UNSHIP / COMPETING", {"NO-SHIP", "NO_SHIP", "UNSHIP", "COMPETING"}),
    ("⚠️ INSUFFICIENT_DATA / FLAG / INFO", {"INSUFFICIENT_DATA", "FLAG", "INFO"}),
    ("❓ UNKNOWN / OTHER", {"UNKNOWN"}),
]


def group_for(verdict: str) -> str:
    for name, members in VERDICT_GROUPS:
        if verdict in members:
            return name
    return "❓ UNKNOWN / OTHER"


def main() -> None:
    commits = parse_commits()
    findings = collect_findings()

    rows = []
    tonight_only = set(range(75, 135))
    for n in sorted(findings):
        if n not in tonight_only:
            continue
        info = findings[n]
        sha, msg = commit_for_exp(commits, n)
        rows.append({
            "n": n,
            "title": info["title"] or f"exp{n}",
            "verdict": info["verdict"],
            "sharpe": info["sharpe"],
            "sha": sha,
            "msg": msg,
            "path": info["path"],
        })

    commit_only_nums = {
        int(m.group(1))
        for _, msg in commits
        if (m := re.search(r"\bexp(\d+)\b", msg))
    }
    findings_nums = {r["n"] for r in rows}
    missing_findings = sorted((commit_only_nums - findings_nums) & tonight_only)
    for n in missing_findings:
        sha, msg = commit_for_exp(commits, n)
        rows.append({
            "n": n,
            "title": f"exp{n} (commit only — no findings.md)",
            "verdict": "DOC_ONLY" if n in (124, 129, 131, 132, 133, 134) else "MISSING",
            "sharpe": "",
            "sha": sha,
            "msg": msg,
            "path": None,
        })

    # Group by verdict
    grouped: dict[str, list] = defaultdict(list)
    for r in rows:
        verdict = r["verdict"]
        if verdict in {"DOC_ONLY", "MISSING"}:
            grouped["📝 META / DOC / FAILED"].append(r)
        else:
            grouped[group_for(verdict)].append(r)

    group_order = [name for name, _ in VERDICT_GROUPS] + ["📝 META / DOC / FAILED"]

    lines: list[str] = []
    lines.append("# SESSION_END — 2026-05-21")
    lines.append("")
    lines.append("_Authoritative archive of the 2026-05-20 → 2026-05-21 autonomous "
                 "research sweep. Generated by `exp134_session_index.py`._")
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    lines.append(
        "Between 22:00 on 2026-05-20 and 05:00 on 2026-05-21 the research org ran "
        f"{len([r for r in rows if r['verdict'] not in {'DOC_ONLY', 'MISSING'}])} "
        "structured experiments (exp75 → exp133) plus a handful of meta / docs / "
        "deployment workers, generating "
        f"{len(commits)} commits. The session validated a single SHIP-grade "
        "breakthrough (exp96 beta-neutral SPY hedge, W6 Sharpe 3.07), stress-tested "
        "it across 6 follow-ups (sub-windows, VIX threshold, cost sensitivity, "
        "single-name removal, 15-yr longitudinal, 2008 GFC), wrote a unified "
        "Wednesday deployment plan (exp124 / exp129), and explicitly killed ~15 "
        "alternative strategy / feature ideas. Production strategy is now "
        "Brokerage-side **inst_score + TIER_S cap + Kelly + exp96 V4 hedge "
        "(Sharpe 3.19)** and IRA-side **inst_score gate alone (Sharpe 1.67 — layers "
        "compete in IRA per exp127)**."
    )
    lines.append("")

    lines.append("## The Headline Finding")
    lines.append("")
    lines.append(
        "**exp96 V4 — beta-neutral SPY hedge — is the breakthrough.** With a "
        "VIX>22 conditional short overlay sized to portfolio beta, the inst_score "
        "gate's W6 Sharpe lifts from 1.67 baseline to **3.07** (idealized). "
        "exp116 confirmed lift in 4/6 walk-forward windows, exp119 showed cost "
        "robustness across a 0-5% borrow sweep, exp121 confirmed the strategy "
        "is not NVDA/NIO-dependent, exp123 extended the result over a 15-year "
        "2010-2025 backtest (Sharpe 2.36 full-period), and exp130 closed the "
        "stress-test loop: in the 2008 GFC the strategy drew down only -7.8% "
        "vs SPY's -55.2%. exp125 / exp126 / exp127 then turned the finding into "
        "a per-account deployment plan: Brokerage runs the full stack "
        "(Sharpe 3.19); IRA accounts (no shorting) run inst_score gate alone "
        "(Sharpe 1.67 — exp127 confirmed layering Kelly/stacking/vol-target on "
        "top of inst_score in IRAs lowers Sharpe to 1.21). exp122 added the "
        "execution caveat: realistic SPY slippage at 1bps preserves Sharpe ≈ 2.97; "
        "sloppy 5bps + T+1 fills collapse to 1.48, so limit-orders-at-mid in "
        "regular session is mandatory."
    )
    lines.append("")

    lines.append("## Decisions the operator needs to make Wednesday")
    lines.append("")
    lines.append(
        "1. **Ship exp96 V4 hedge in the brokerage account — yes/no?** "
        "Headline Sharpe 3.07 / 5-test validated / -7.8% in 2008 GFC. "
        "Reading order: `output/DEPLOYMENT_PLAN_2026-05-21.md` → "
        "`output/EXP131_DAY1_ORDERS_2026-05-21.md` → `output/exp96_findings.md` → "
        "`output/exp130_findings.md`."
    )
    lines.append(
        "2. **Hedge ratio 1.0× or 1.50×?** exp126 sweep found Sharpe peaks at "
        "hedge-ratio=1.50 (Sharpe 3.22, slightly net-short in VIX>22 regime) vs "
        "1.0 baseline (Sharpe 3.07). 1.50 is the boundary peak — overfit risk "
        "is real. Default recommendation: ship at 1.0; flag 1.50 as a Phase-2 "
        "tweak after 30 days of live data."
    )
    lines.append(
        "3. **Apply TIER_D removal proposal — yes/no?** 16 tickers proposed for "
        "drop, INTC retained as conviction hold. Expected +$2,662/yr. "
        "Review: `output/tier_d_removal_proposal_2026-05-20.md`; apply via "
        "`python output/tier_d_removal_apply.py --dry-run` first."
    )
    lines.append(
        "4. **Merge the exp132 CLAUDE.md V3 update?** Documents V3 promotion of "
        "exp96 V4 + per-account routing + active SELL gates clarification. "
        "Diff-friendly; the operator reviews `output/CLAUDE_MD_UPDATE_PROPOSAL_2026-05-21.md` "
        "then applies."
    )
    lines.append("")

    lines.append("## Full experiment index")
    lines.append("")
    for group in group_order:
        items = grouped.get(group, [])
        if not items:
            continue
        items.sort(key=lambda r: r["n"])
        lines.append(f"### {group}  ({len(items)})")
        lines.append("")
        lines.append("| # | Title | Verdict | Sharpe | Commit | Findings |")
        lines.append("|---|---|---|---|---|---|")
        for r in items:
            title = (r["title"] or "").replace("|", "\\|")
            # Trim leading "expN " from title
            title = re.sub(rf"^exp{r['n']}\b[\s:\-—]*", "", title, flags=re.I)
            if not title:
                title = "(no title)"
            sharpe = r["sharpe"] or "—"
            sha = r["sha"][:7] if r["sha"] else "—"
            link = f"[exp{r['n']}_findings.md]({r['path'].name})" if r["path"] else "—"
            lines.append(
                f"| exp{r['n']} | {title[:90]} | {r['verdict']} | {sharpe} | "
                f"{sha} | {link} |"
            )
        lines.append("")

    lines.append("## Failed / Missing experiments")
    lines.append("")
    lines.append(
        "The following experiment IDs were spawned but produced no `findings.md` "
        "(silent crashes, partial runs, or worker timeouts):"
    )
    lines.append("")
    declared_missing = [80, 90, 91, 103, 104, 105, 106, 107, 114]
    have = set(findings.keys())
    for n in declared_missing:
        if n in have:
            continue
        sha, msg = commit_for_exp(commits, n)
        lines.append(f"- **exp{n}** — {msg or '(no commit either)'}")
    lines.append("")
    lines.append("**What was lost:**")
    lines.append("")
    lines.append("- exp80 multi-strategy ensemble — Sharpe-weighted allocation across "
                 "inst_score / composite / ML. Still grinding past 2h at last sweep; "
                 "no commit. Re-spawn idempotent.")
    lines.append("- exp90 crash stress test — superseded by exp130 (2008 GFC done "
                 "cleanly); recoverable.")
    lines.append("- exp91 Optuna sweep on 32 remaining watchlist tickers — "
                 "long-running; partial results at `output/exp91_results_partial.json`. "
                 "Resumable.")
    lines.append("- **exp103/104/105/106/107** — the exp96 follow-up validation "
                 "batch. Silently crashed (no findings, no commits). exp116/117/119/"
                 "121/122/123/130 were RETRY spawns that recovered the same coverage "
                 "(sub-window robustness, VIX sweep, cost sensitivity, NVDA/NIO "
                 "ablation, longitudinal, stress test). **Net: nothing important "
                 "lost** — exp96 V4 ended fully validated.")
    lines.append("- exp114 — number skipped; not spawned.")
    lines.append("")
    lines.append("**Recoverable in next session:** exp80 (respawn), exp91 "
                 "(`exp91_optuna_remaining_tickers.py` already on disk).")
    lines.append("")

    lines.append("## Full commit list (newest first)")
    lines.append("")
    lines.append("```")
    for sha, msg in commits:
        lines.append(f"{sha} {msg}")
    lines.append("```")
    lines.append("")
    lines.append(
        f"_End of session index. {len(commits)} commits, {len(findings)} findings "
        f"files, {len(rows)} experiments archived._"
    )

    TARGET.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {TARGET} ({TARGET.stat().st_size} bytes, {len(lines)} lines)")
    print(f"Commits: {len(commits)} | Experiments archived: {len(rows)} | "
          f"Missing findings: {missing_findings}")


if __name__ == "__main__":
    main()
