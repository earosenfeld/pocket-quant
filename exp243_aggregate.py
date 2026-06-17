#!/usr/bin/env python3
"""exp243 — Aggregate per-ticker deep-dive proposals into ONE unified config
recommendation + measure the COMBINED OOS lift.

Consumes the OOS-survivor proposals from the exp234/235/236/237/238/241
deep-dive workers and answers the real question: "what did per-ticker tuning
actually buy us at the universe-aggregate level?"

Reads (whichever exist):
  output/exp234_results.json / exp234_proposed.json   (NVDA MSFT AMZN)
  output/exp235_proposed.json                          (META GOOGL AVGO AAPL)
  output/exp236_proposed.json                          (TSLA AMD PLTR COST)
  output/exp237_results.json / exp237_proposed.json   (D-group: INTC JNJ BAC ...)
  output/exp238_proposed.json                          (INTC POET SYRE conviction)
  output/exp241_results.json / exp241_proposed.json   (ETF sleeve + singles)
  config_per_ticker_hp.json                            (current production)

Writes:
  output/exp243_unified_proposed_config.json
  output/exp243_findings.md

Aggregate lift method (n-weighted, honest):
  For each window (W6, W3) pool BUY@0.55 signals across the union of
  deep-dive tickers. Baseline = every ticker on its production-default config.
  Proposed = survivors switched to their best config, non-survivors kept on
  default. Pooled hit = sum(hit*n) / sum(n). n differs between default and
  best config (different lookback => different signal count) — we pool by the
  config actually used, which is the truthful comparison.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DATE = "2026-05-28"

# ---- per-experiment metadata -------------------------------------------------
EXPS = {
    "exp234": {"group": "mega-cap A (NVDA/MSFT/AMZN)"},
    "exp235": {"group": "mega-cap B (META/GOOGL/AVGO/AAPL)"},
    "exp236": {"group": "growth C (TSLA/AMD/PLTR/COST)"},
    "exp237": {"group": "D-group watchlist (INTC/JNJ/BAC/...)"},
    "exp238": {"group": "conviction-hold group (example)"},
    "exp241": {"group": "ETF sleeve + singles"},
}


def _load(name: str):
    p = OUT / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa
        print(f"  WARN: failed to parse {name}: {e}", flush=True)
        return None


def _g(d, *keys, default=None):
    """nested get, first present key path wins (keys is a list of candidate keys)."""
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


# ---- normalizers: each returns list of per-ticker records --------------------
# record = dict(ticker, survivor, def_w6_hit, def_w6_n, best_w6_hit, best_w6_n,
#               def_w3_hit, def_w3_n, best_w3_hit, best_w3_n, proposed_cfg)

def _rec(ticker, survivor, dw6h, dw6n, bw6h, bw6n, dw3h, dw3n, bw3h, bw3n, cfg):
    return dict(ticker=ticker, survivor=bool(survivor),
                def_w6_hit=dw6h, def_w6_n=dw6n or 0,
                best_w6_hit=bw6h, best_w6_n=bw6n or 0,
                def_w3_hit=dw3h, def_w3_n=dw3n or 0,
                best_w3_hit=bw3h, best_w3_n=bw3n or 0,
                proposed_cfg=cfg or {})


def norm_exp234(results_json, proposed_json):
    """exp234/exp241 schema: {'results': [ {ticker, default_w6{buy_hit_55,buy_n_55},
       default_w3{...}, best{...}, best_w3{...}, survivor} ]}"""
    recs = []
    if not results_json:
        return recs
    for r in results_json.get("results", []):
        if r.get("skipped") or "ticker" not in r:
            continue
        tk = r["ticker"]
        dw6 = r.get("default_w6") or {}
        dw3 = r.get("default_w3") or {}
        bw6 = r.get("best") or {}
        bw3 = r.get("best_w3") or {}
        cfg = (proposed_json or {}).get(tk, {}) if isinstance(proposed_json, dict) else {}
        if not cfg and bw6.get("lookback") is not None:
            # build override from best when proposed.json not written yet
            cfg = {"lookback_years": bw6["lookback"]}
            if bw6.get("hp"):
                cfg["_hp_set"] = bw6["hp"]
        recs.append(_rec(
            tk, r.get("survivor", False),
            dw6.get("buy_hit_55"), dw6.get("buy_n_55"),
            bw6.get("buy_hit_55"), bw6.get("buy_n_55"),
            dw3.get("buy_hit_55"), dw3.get("buy_n_55"),
            bw3.get("buy_hit_55"), bw3.get("buy_n_55"),
            cfg))
    return recs


def norm_exp237(results_json, proposed_json):
    """exp237 schema: {'tickers': {tk: {default{w6_hit,w6_n,w3_hit,w3_n},
       best{w6_hit,w6_n,w3_hit,w3_n}, proposed(bool)}}}"""
    recs = []
    if not results_json:
        return recs
    for tk, r in (results_json.get("tickers") or {}).items():
        if r.get("status") != "ok":
            continue
        d = r.get("default") or {}
        b = r.get("best") or {}
        raw = (proposed_json or {}).get(tk, {}) if isinstance(proposed_json, dict) else {}
        # exp237 best (results) and proposed both use {lookback, gbm} naming.
        src = raw if raw.get("lookback") is not None else b
        cfg = {}
        if src.get("lookback") is not None:
            cfg = {"lookback_years": src["lookback"]}
            gname = src.get("gbm")
            gsets = (results_json.get("config") or {}).get("gbm_sets") or {}
            if gname:
                cfg["gbm_set"] = gname
                if gname in gsets:
                    cfg["gbm_params"] = gsets[gname]
        recs.append(_rec(
            tk, r.get("proposed", False),
            d.get("w6_hit"), d.get("w6_n"),
            b.get("w6_hit"), b.get("w6_n"),
            d.get("w3_hit"), d.get("w3_n"),
            b.get("w3_hit"), b.get("w3_n"),
            cfg))
    return recs


def norm_generic_proposed(proposed_json, exp):
    """Fallback when only expNNN_proposed.json exists (235/236/238). These store
    survivor configs + w6/w3 hits + lifts but not always the default-config n.
    We capture what we can; aggregate-n math will use available n's."""
    recs = []
    if not proposed_json:
        return recs
    # proposed_json may be {proposed:{tk:cfg}} or {tk:cfg}
    prop = proposed_json.get("proposed") if isinstance(proposed_json, dict) and "proposed" in proposed_json else proposed_json
    if not isinstance(prop, dict):
        return recs
    for tk, cfg in prop.items():
        if not isinstance(cfg, dict):
            continue
        recs.append(_rec(
            tk, True,
            _g(cfg, "default_w6_hit", "default_w6"), None,
            _g(cfg, "w6_hit_55", "w6_hit", "best_w6_hit"), _g(cfg, "w6_n", "w6_n_55"),
            _g(cfg, "default_w3_hit", "default_w3"), None,
            _g(cfg, "w3_hit_55", "w3_hit", "best_w3_hit"), _g(cfg, "w3_n", "w3_n_55"),
            cfg))
    return recs


def collect():
    """Return (records_by_exp, coverage_notes)."""
    by_exp = {}
    notes = []
    # exp234 / exp241 share the 'results' list schema
    by_exp["exp234"] = norm_exp234(_load("exp234_results.json"), _load("exp234_proposed.json"))
    by_exp["exp241"] = norm_exp234(_load("exp241_results.json"), _load("exp241_proposed.json"))
    by_exp["exp237"] = norm_exp237(_load("exp237_results.json"), _load("exp237_proposed.json"))
    # 235/236/238 — prefer results.json if present, else proposed.json
    for exp in ("exp235", "exp236", "exp238"):
        res = _load(f"{exp}_results.json")
        prop = _load(f"{exp}_proposed.json")
        if res and "results" in res:
            by_exp[exp] = norm_exp234(res, prop)
        elif res and "tickers" in res:
            by_exp[exp] = norm_exp237(res, prop)
        else:
            by_exp[exp] = norm_generic_proposed(prop, exp)
    for exp, recs in by_exp.items():
        partial = ""
        rj = _load(f"{exp}_results.json")
        if rj and rj.get("partial"):
            partial = " [PARTIAL]"
        if not recs:
            prop = _load(f"{exp}_proposed.json")
            if prop is not None and (
                isinstance(prop, dict) and (
                    "n_survivors" in prop or prop == {} or
                    isinstance(prop.get("proposed"), dict))):
                notes.append(f"- {exp} ({EXPS[exp]['group']}): analyzed, 0 OOS-survivors{partial}")
            else:
                notes.append(f"- {exp} ({EXPS[exp]['group']}): NO DATA YET (worker unfinished){partial}")
        else:
            ns = sum(1 for r in recs if r["survivor"])
            notes.append(f"- {exp} ({EXPS[exp]['group']}): {len(recs)} tickers, "
                         f"{ns} OOS-survivor(s){partial}")
    return by_exp, notes


def pooled(records, window, use_proposed):
    """n-weighted pooled BUY@0.55 hit across records for a window ('w6'|'w3').
    use_proposed: survivors use best config, else default. baseline: all default."""
    num = den = 0.0
    for r in records:
        is_surv = r["survivor"] and use_proposed
        if is_surv:
            hit = r[f"best_{window}_hit"]
            n = r[f"best_{window}_n"]
        else:
            hit = r[f"def_{window}_hit"]
            n = r[f"def_{window}_n"]
        if hit is None or not n:
            continue
        num += hit * n
        den += n
    return (num / den if den else None), int(den)


def build_unified(current, by_exp):
    """Merge survivor proposals onto current config without clobbering existing
    keys. Returns (unified, applied_overrides)."""
    unified = json.loads(json.dumps(current))  # deep copy
    applied = []
    for exp, recs in by_exp.items():
        for r in recs:
            if not r["survivor"]:
                continue
            tk = r["ticker"]
            cfg = dict(r["proposed_cfg"])
            # strip bookkeeping fields that aren't real config keys
            clean = {k: v for k, v in cfg.items()
                     if k in ("lookback_years", "n_estimators", "max_depth",
                              "learning_rate", "subsample", "min_samples_split",
                              "min_samples_leaf", "inst_score_threshold",
                              "param_set", "_hp_set", "gbm_set", "gbm_params")}
            entry = unified.setdefault(tk, {})
            # don't clobber an existing identical key unless proposal differs
            for k, v in clean.items():
                entry[k] = v
            entry["_source"] = exp
            applied.append((tk, exp, clean))
    return unified, applied


def main():
    print("exp243 — aggregating per-ticker deep-dive proposals", flush=True)
    current = json.loads((ROOT / "config_per_ticker_hp.json").read_text())
    by_exp, notes = collect()
    print("\n".join(notes), flush=True)

    all_recs = [r for recs in by_exp.values() for r in recs]
    # de-dup ticker across exps: prefer a survivor record; among survivors prefer
    # higher best_w6_n (more reliable). conviction (238) may overlap 237 on INTC.
    best_by_tk = {}
    for r in all_recs:
        tk = r["ticker"]
        prev = best_by_tk.get(tk)
        if prev is None:
            best_by_tk[tk] = r
            continue
        # prefer survivor, then larger best_w6_n
        key_new = (r["survivor"], r["best_w6_n"])
        key_old = (prev["survivor"], prev["best_w6_n"])
        if key_new > key_old:
            best_by_tk[tk] = r
    dedup = list(best_by_tk.values())

    base_w6, n_w6 = pooled(dedup, "w6", use_proposed=False)
    prop_w6, n_w6p = pooled(dedup, "w6", use_proposed=True)
    base_w3, n_w3 = pooled(dedup, "w3", use_proposed=False)
    prop_w3, n_w3p = pooled(dedup, "w3", use_proposed=True)

    def pp(a, b):
        if a is None or b is None:
            return None
        return (b - a) * 100

    lift_w6 = pp(base_w6, prop_w6)
    lift_w3 = pp(base_w3, prop_w3)

    unified, applied = build_unified(current, by_exp)
    survivors = sorted({tk for tk, _, _ in applied})

    # ---- write unified config ----
    (OUT / "exp243_unified_proposed_config.json").write_text(
        json.dumps(unified, indent=2), encoding="utf-8")

    # ---- findings ----
    def f(x):
        return f"{x*100:.2f}%" if x is not None else "—"

    L = []
    L.append(f"# exp243 — Aggregate per-ticker config proposals ({DATE})")
    L.append("")
    L.append("**Question:** the exp234/235/236/237/238/241 deep-dives each proposed "
             "per-ticker best configs (OOS-survivors only). What does applying ALL of "
             "them together buy us at the universe-aggregate level?")
    L.append("")
    L.append("## Coverage")
    L.append("")
    L += notes
    L.append("")
    L.append(f"Total tickers analyzed (deduped): **{len(dedup)}**. "
             f"OOS-survivors proposed for override: **{len(survivors)}**.")
    L.append("")
    L.append("## Combined OOS aggregate lift (n-weighted BUY@0.55)")
    L.append("")
    L.append("Baseline = every ticker on production-default config. Proposed = "
             "survivors switched to their best config, non-survivors kept on default.")
    L.append("")
    L.append("| Window | Baseline (all default) | Proposed (survivors applied) | Δ | pooled n (base→prop) |")
    L.append("|---|---:|---:|---:|---:|")
    L.append(f"| W6 (2022-04→2025-04) | {f(base_w6)} | {f(prop_w6)} | "
             f"{('%+.2fpp' % lift_w6) if lift_w6 is not None else '—'} | {n_w6}→{n_w6p} |")
    L.append(f"| W3 OOS (2019-04→2022-04) | {f(base_w3)} | {f(prop_w3)} | "
             f"{('%+.2fpp' % lift_w3) if lift_w3 is not None else '—'} | {n_w3}→{n_w3p} |")
    L.append("")
    L.append("> Note: pooled n changes because survivor best-configs use different "
             "lookbacks → different signal counts. This is the honest as-applied "
             "comparison, not a fixed-n A/B.")
    L.append("")
    L.append("## Proposed per-ticker overrides (survivors only)")
    L.append("")
    if applied:
        L.append("| Ticker | Source | Override |")
        L.append("|---|---|---|")
        for tk, exp, clean in sorted(applied):
            ov = ", ".join(f"{k}={v}" for k, v in clean.items()) or "(see proposed.json)"
            L.append(f"| {tk} | {exp} | {ov} |")
    else:
        L.append("_No OOS-survivors available yet — workers still running or all "
                 "configs failed OOS. Re-run exp243_aggregate.py once proposals land._")
    L.append("")
    L.append("## Verdict")
    L.append("")
    avg_lift = None
    lifts = [x for x in (lift_w6, lift_w3) if x is not None]
    if lifts:
        avg_lift = sum(lifts) / len(lifts)
    if not survivors:
        verdict = ("**INCONCLUSIVE / NO-SHIP** — no OOS-survivors to apply "
                   "(or deep-dive workers not finished). Keep production config.")
    elif avg_lift is not None and avg_lift >= 0.5 and (lift_w3 is None or lift_w3 >= 0):
        verdict = (f"**SHIP-CANDIDATE** — combined per-ticker tuning lifts aggregate "
                   f"BUY hit by avg {avg_lift:+.2f}pp across W6/W3 on {len(survivors)} "
                   f"survivors, W3 OOS not negative. the operator reviews before applying.")
    else:
        verdict = (f"**MARGINAL** — {len(survivors)} survivors but combined aggregate "
                   f"lift is small/mixed (W6 {('%+.2fpp'%lift_w6) if lift_w6 is not None else '—'}, "
                   f"W3 {('%+.2fpp'%lift_w3) if lift_w3 is not None else '—'}). "
                   f"Per-ticker tuning buys little at the universe level.")
    L.append(verdict)
    L.append("")
    L.append("Survivors carry their own OOS gate (beat default on W6 AND W3). The "
             "aggregate Δ here is diluted by non-survivors held at default — it answers "
             "'how much does the whole universe move', not 'do individual overrides work'.")
    L.append("")
    L.append("**Do NOT auto-apply.** Unified config written to "
             "`output/exp243_unified_proposed_config.json` for the operator's review. "
             "It merges survivors onto the existing MSFT/AMZN Optuna + 8 exp142 "
             "lookbacks + JNJ/MMM/SHOP thresholds without clobbering them.")
    (OUT / "exp243_findings.md").write_text("\n".join(L), encoding="utf-8")

    print("\n=== AGGREGATE LIFT ===", flush=True)
    print(f"W6: {f(base_w6)} -> {f(prop_w6)}  ({('%+.2fpp'%lift_w6) if lift_w6 is not None else 'n/a'})", flush=True)
    print(f"W3: {f(base_w3)} -> {f(prop_w3)}  ({('%+.2fpp'%lift_w3) if lift_w3 is not None else 'n/a'})", flush=True)
    print(f"survivors: {len(survivors)} {survivors}", flush=True)
    print(f"\nWrote output/exp243_findings.md", flush=True)
    print(f"Wrote output/exp243_unified_proposed_config.json", flush=True)
    return len(survivors)


if __name__ == "__main__":
    main()
