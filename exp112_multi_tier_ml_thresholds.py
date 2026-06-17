"""
exp112 — Tier-conditional ML probability thresholds on the exp99 stacking signal.

Hypothesis: a uniform 0.55 BUY threshold on the stacked ML probability is
suboptimal. Higher-tier tickers (TIER_S/A) have a higher baseline edge, so a
LOOSER threshold should retain quality buys we currently discard. Lower-tier
tickers (TIER_C/D) need STRICTER confirmation to avoid noise.

Method
------
- Reuse the exp99 pipeline (per-ticker stacking via PurgedTimeSeriesSplit on
  the 5d + 20d production GBMs) to produce OOF stacked probabilities, ground
  truth labels, and forward 20d returns over the W6 holdout.
- Read tier assignments from ``output/ticker_edge_tiers.json``.
- For each variant (V1 uniform / V2 mild / V3 wide / V4 skip-ML for S+A),
  apply the per-tier threshold to the pooled rows and report:
    - BUY hit rate (P(Target=1 | buy))
    - n buys
    - mean forward 20d return per buy
    - "buy Sharpe" = mean / std * sqrt(252/20)  (informational; not a real
      portfolio Sharpe — buys overlap, no sizing/turnover modelled)
    - Per-tier breakdown

Substitution caveat: the exp99 ticker set (NVDA=S, MSFT=A, AMZN=B, META=B,
JNJ=C) lacks any TIER_D names, so V3/V4 cannot validate the TIER_D leg. The
tier-conditional scheme is still evaluated on the tiers present.

Verdict
-------
- Best variant pooled hit > 75% AND buy Sharpe > 1.7 → SHIP
- Best variant pooled hit <= exp99 stacking baseline → uniform threshold wins
- Otherwise NO-SHIP

Run: ``.venv/Scripts/python.exe exp112_multi_tier_ml_thresholds.py``
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_pipeline import build_feature_matrix
from ensemble import predict_ensemble
from model import PurgedTimeSeriesSplit
from multi_horizon import load_5d_model
from persistence import load_ensemble

logging.basicConfig(level=logging.WARNING)
OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

WINDOW_W6 = ("2022-04-01", "2025-04-01")
WARMUP_MONTHS = 14
HORIZON_20D = 20
TICKERS = ["NVDA", "MSFT", "AMZN", "META", "JNJ"]

# Variant thresholds: tier -> ML probability threshold (None = skip ML gate,
# i.e. accept every row as a buy candidate from a pure-ML perspective)
VARIANTS = {
    "V1_uniform_0p55": {
        "TIER_S": 0.55, "TIER_A": 0.55, "TIER_B": 0.55,
        "TIER_C": 0.55, "TIER_D": 0.55,
    },
    "V2_mild_tier_spread": {
        "TIER_S": 0.50, "TIER_A": 0.55, "TIER_B": 0.55,
        "TIER_C": 0.60, "TIER_D": 0.65,
    },
    "V3_wide_tier_spread": {
        "TIER_S": 0.45, "TIER_A": 0.50, "TIER_B": 0.55,
        "TIER_C": 0.65, "TIER_D": 0.75,
    },
    "V4_skip_ml_for_S_A": {
        "TIER_S": None, "TIER_A": None, "TIER_B": 0.55,
        "TIER_C": 0.55, "TIER_D": 0.55,
    },
}
BASELINE_VARIANT = "V1_uniform_0p55"


def _warmup_start(window_start: str) -> str:
    ts = pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)
    return ts.strftime("%Y-%m-%d")


def _score_5d(ticker: str, df: pd.DataFrame) -> np.ndarray | None:
    payload = load_5d_model(ticker)
    if payload is None:
        return None
    cols = payload["feature_cols"]
    if any(c not in df.columns for c in cols):
        return None
    X = df[cols].values.astype(np.float64)
    X = np.clip(X, payload["winsor_lo"], payload["winsor_hi"])
    X = payload["scaler"].transform(X)
    raw = payload["gbm"].predict_proba(X)[:, 1]
    return payload["calibrator"].predict(raw).astype(np.float64)


def _score_20d(ticker: str, df: pd.DataFrame) -> np.ndarray | None:
    model_path = Path("models") / ticker.replace("^", "IDX_") / "ensemble"
    if not model_path.exists():
        return None
    try:
        ens = load_ensemble(path=str(model_path))
    except Exception as e:
        print(f"  [{ticker}] 20d load failed: {e}", flush=True)
        return None
    cols = ens.feature_columns
    if any(c not in df.columns for c in cols):
        return None
    return predict_ensemble(ens, df).astype(np.float64)


def _load_tier_map() -> dict[str, str]:
    raw = json.loads(Path("output/ticker_edge_tiers.json").read_text(encoding="utf-8"))
    return {row["ticker"]: row["tier"] for row in raw["tickers"]}


def _fwd_ret_20d_from_close(close: pd.Series, h: int = HORIZON_20D) -> pd.Series:
    return close.pct_change(h).shift(-h)


def evaluate_ticker(ticker: str, tier: str) -> dict | None:
    ws, we = WINDOW_W6
    fetch_start = _warmup_start(ws)
    print(f"\n[{ticker}] tier={tier} fetch={fetch_start} window={ws}..{we}", flush=True)

    try:
        feat = build_feature_matrix(
            ticker, fetch_start, we, use_cache=True, horizon=HORIZON_20D,
        )
    except Exception as e:
        print(f"  [{ticker}] feature build failed: {e}", flush=True)
        return None

    # Need a Close column to recover fwd returns. build_feature_matrix keeps Close.
    if "Close" not in feat.columns:
        print(f"  [{ticker}] no Close col after feature build", flush=True)
        return None
    fwd_ret = _fwd_ret_20d_from_close(feat["Close"])
    feat = feat.assign(_fwd_ret=fwd_ret)

    feat = feat[feat.index >= pd.Timestamp(ws)]
    if len(feat) > HORIZON_20D:
        feat = feat.iloc[:-HORIZON_20D]
    if len(feat) < 100:
        print(f"  [{ticker}] too few rows ({len(feat)})", flush=True)
        return None

    p_5d = _score_5d(ticker, feat)
    p_20d = _score_20d(ticker, feat)
    if p_5d is None or p_20d is None:
        print(f"  [{ticker}] missing base predictions", flush=True)
        return None

    n = min(len(feat), len(p_5d), len(p_20d))
    feat = feat.iloc[-n:]
    p_5d = p_5d[-n:]
    p_20d = p_20d[-n:]

    y = feat["Target"].to_numpy(dtype=np.float64)
    r = feat["_fwd_ret"].to_numpy(dtype=np.float64)

    meta_X = np.column_stack([
        p_5d, p_20d, p_5d * p_20d, p_5d - p_20d, np.abs(p_5d - p_20d),
    ])

    tscv = PurgedTimeSeriesSplit(n_splits=5, embargo=20)
    oof_meta = np.full(len(y), np.nan)
    for tr_idx, te_idx in tscv.split(meta_X):
        if len(tr_idx) < 40 or len(te_idx) < 5:
            continue
        if len(np.unique(y[tr_idx])) < 2:
            continue
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(meta_X[tr_idx])
        Xte_s = sc.transform(meta_X[te_idx])
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xtr_s, y[tr_idx])
        oof_meta[te_idx] = clf.predict_proba(Xte_s)[:, 1]

    valid = ~np.isnan(oof_meta) & ~np.isnan(r)
    if valid.sum() < 50:
        print(f"  [{ticker}] insufficient OOF rows ({valid.sum()})", flush=True)
        return None

    return {
        "ticker": ticker,
        "tier": tier,
        "n_valid": int(valid.sum()),
        "stacked": oof_meta[valid],
        "y": y[valid],
        "fwd_ret": r[valid],
    }


def _buy_stats(prob: np.ndarray, y: np.ndarray, r: np.ndarray, thr: float | None):
    """Return (n_buys, hit, mean_ret, buy_sharpe). thr=None → take all rows."""
    sel = np.ones_like(prob, dtype=bool) if thr is None else (prob >= thr)
    n = int(sel.sum())
    if n == 0:
        return n, None, None, None
    y_sel = y[sel]
    r_sel = r[sel]
    hit = float(y_sel.mean())
    mean_ret = float(np.nanmean(r_sel))
    sd = float(np.nanstd(r_sel, ddof=1)) if n > 1 else float("nan")
    if not sd or math.isnan(sd) or sd == 0:
        bs = None
    else:
        # Annualization: 20d horizon → sqrt(252/20) ≈ 3.55. Informational only.
        bs = (mean_ret / sd) * math.sqrt(252.0 / HORIZON_20D)
    return n, hit, mean_ret, bs


def evaluate_variant(name: str, thresholds: dict, per_ticker: list[dict]) -> dict:
    pooled_sel = []  # list of (prob, y, r) after applying per-tier thresholds
    per_tier = {}
    for r_info in per_ticker:
        tier = r_info["tier"]
        thr = thresholds.get(tier, 0.55)
        prob = r_info["stacked"]
        y = r_info["y"]
        ret = r_info["fwd_ret"]
        sel = np.ones_like(prob, dtype=bool) if thr is None else (prob >= thr)
        pooled_sel.append((y[sel], ret[sel]))
        # Per-tier bucket (accumulate across tickers in same tier)
        bucket = per_tier.setdefault(tier, {"y": [], "r": [], "tickers": []})
        bucket["y"].append(y[sel])
        bucket["r"].append(ret[sel])
        bucket["tickers"].append(r_info["ticker"])

    y_pool = np.concatenate([s[0] for s in pooled_sel]) if pooled_sel else np.array([])
    r_pool = np.concatenate([s[1] for s in pooled_sel]) if pooled_sel else np.array([])
    n = len(y_pool)
    if n == 0:
        pooled = {"n_buys": 0, "hit": None, "mean_ret": None, "buy_sharpe": None}
    else:
        sd = float(np.nanstd(r_pool, ddof=1)) if n > 1 else float("nan")
        bs = (float(np.nanmean(r_pool)) / sd) * math.sqrt(252.0 / HORIZON_20D) if sd and not math.isnan(sd) and sd != 0 else None
        pooled = {
            "n_buys": int(n),
            "hit": round(float(y_pool.mean()), 4),
            "mean_ret": round(float(np.nanmean(r_pool)), 4),
            "buy_sharpe": round(bs, 3) if bs is not None else None,
        }

    tier_summary = {}
    for tier, bucket in per_tier.items():
        ys = np.concatenate(bucket["y"]) if bucket["y"] else np.array([])
        rs = np.concatenate(bucket["r"]) if bucket["r"] else np.array([])
        if len(ys) == 0:
            tier_summary[tier] = {"n_buys": 0, "hit": None, "mean_ret": None,
                                  "tickers": bucket["tickers"]}
            continue
        tier_summary[tier] = {
            "n_buys": int(len(ys)),
            "hit": round(float(ys.mean()), 4),
            "mean_ret": round(float(np.nanmean(rs)), 4),
            "tickers": bucket["tickers"],
            "threshold": thresholds.get(tier, 0.55),
        }

    return {
        "variant": name,
        "thresholds": thresholds,
        "pooled": pooled,
        "per_tier": tier_summary,
    }


def decide_verdict(variant_results: list[dict]) -> tuple[str, dict]:
    baseline = next(v for v in variant_results if v["variant"] == BASELINE_VARIANT)
    base_hit = baseline["pooled"]["hit"] or 0.0
    base_sharpe = baseline["pooled"]["buy_sharpe"] or 0.0

    best = None
    for v in variant_results:
        h = v["pooled"]["hit"] or 0.0
        if best is None or h > best["pooled"]["hit"]:
            best = v
    best_hit = best["pooled"]["hit"] or 0.0
    best_sharpe = best["pooled"]["buy_sharpe"] or 0.0

    ship = best_hit > 0.75 and best_sharpe > 1.7 and best["variant"] != BASELINE_VARIANT
    no_lift = best_hit <= base_hit + 1e-6  # baseline ties or wins

    if ship:
        verdict = "SHIP"
    elif no_lift:
        verdict = "NO-SHIP (uniform threshold is right)"
    else:
        verdict = "NO-SHIP"

    return verdict, {
        "baseline_variant": BASELINE_VARIANT,
        "baseline_hit": base_hit,
        "baseline_buy_sharpe": base_sharpe,
        "best_variant": best["variant"],
        "best_hit": best_hit,
        "best_buy_sharpe": best_sharpe,
        "delta_hit_pp": round((best_hit - base_hit) * 100.0, 2),
    }


def write_findings(variants: list[dict], verdict: str, vinfo: dict,
                   per_ticker: list[dict]) -> Path:
    lines = [
        "# exp112 — Tier-conditional ML probability thresholds",
        "",
        f"**VERDICT: {verdict}**",
        "",
        f"- Best variant: `{vinfo['best_variant']}` — pooled BUY hit "
        f"{vinfo['best_hit']:.4f}, buy_sharpe {vinfo['best_buy_sharpe']}",
        f"- Baseline (uniform 0.55): pooled BUY hit {vinfo['baseline_hit']:.4f}, "
        f"buy_sharpe {vinfo['baseline_buy_sharpe']}",
        f"- Delta hit: {vinfo['delta_hit_pp']:+.2f}pp",
        f"- SHIP rule: best variant hit > 75% AND buy_sharpe > 1.7 (and not the baseline).",
        "",
        "## Setup",
        "",
        f"- Window: W6 (2022-04-01 → 2025-04-01)",
        f"- Tickers (5): " + ", ".join(
            f"{r['ticker']}={r['tier'].replace('TIER_','')}" for r in per_ticker
        ),
        "- Stacked probability: same OOF meta-LogReg pipeline as exp99 "
        "(PurgedTimeSeriesSplit, embargo=20), built on production 5d + 20d GBMs.",
        "- Forward 20d return recovered from Close via `close.pct_change(20).shift(-20)`.",
        "- `buy_sharpe` = mean_ret/std_ret × √(252/20). Informational only; ignores "
        "position sizing, turnover, overlap, and costs.",
        "",
        "## Caveats",
        "",
        "- The exp99 5-ticker subset has NO TIER_D names. V3 and V4 cannot validate "
        "  the TIER_D leg (no buys generated under that bucket — falls back to NaN).",
        "- Base 5d/20d models were trained on full history, which overlaps W6. "
        "  Absolute hit rates are inflated; trust relative comparisons.",
        "",
        "## Variant results (pooled)",
        "",
        "| Variant | Thresholds (S/A/B/C/D) | n buys | hit | mean ret | buy_sharpe |",
        "|---|---|---|---|---|---|",
    ]
    for v in variants:
        t = v["thresholds"]
        thr_str = "/".join(
            "skip" if t.get(f"TIER_{x}") is None else f"{t.get(f'TIER_{x}'):.2f}"
            for x in ["S", "A", "B", "C", "D"]
        )
        p = v["pooled"]
        hit = f"{p['hit']:.4f}" if p["hit"] is not None else "—"
        mr = f"{p['mean_ret']:+.4f}" if p["mean_ret"] is not None else "—"
        bs = f"{p['buy_sharpe']:.2f}" if p["buy_sharpe"] is not None else "—"
        lines.append(f"| {v['variant']} | {thr_str} | {p['n_buys']} | {hit} | {mr} | {bs} |")

    lines += [
        "",
        "## Per-tier breakdown (per variant)",
        "",
    ]
    for v in variants:
        lines.append(f"### {v['variant']}")
        lines.append("")
        lines.append("| Tier | thr | n buys | hit | mean ret | tickers |")
        lines.append("|---|---|---|---|---|---|")
        for tier in ["TIER_S", "TIER_A", "TIER_B", "TIER_C", "TIER_D"]:
            ti = v["per_tier"].get(tier)
            if ti is None:
                continue
            thr = ti.get("threshold", "?")
            thr_s = "skip" if thr is None else f"{thr:.2f}"
            hit = f"{ti['hit']:.4f}" if ti["hit"] is not None else "—"
            mr = f"{ti['mean_ret']:+.4f}" if ti["mean_ret"] is not None else "—"
            lines.append(
                f"| {tier} | {thr_s} | {ti['n_buys']} | {hit} | {mr} | {','.join(ti['tickers'])} |"
            )
        lines.append("")

    lines += [
        "## Interpretation",
        "",
    ]
    if verdict == "SHIP":
        lines.append(
            f"Best variant `{vinfo['best_variant']}` beats the uniform-0.55 baseline "
            f"({vinfo['delta_hit_pp']:+.2f}pp) AND clears the absolute SHIP bar "
            "(hit > 75%, buy_sharpe > 1.7). Tier-conditional gating produces real lift. "
            "Recommended action: promote tier-conditional thresholds into runner.py BUY gate "
            "logic; re-validate on a wider ticker set that includes TIER_D before full rollout."
        )
    elif "uniform" in verdict.lower():
        lines.append(
            f"No tier-conditional scheme beats the uniform-0.55 baseline "
            f"({vinfo['delta_hit_pp']:+.2f}pp). Looser thresholds on TIER_S/A let in "
            "noise faster than they recover edge; stricter thresholds on TIER_C "
            "remove already-thin BUY counts. Consistent with exp99 (stacking only "
            "marginally beats 20d-only): per-ticker base-rate edge is already "
            "encoded in the stacked probability itself. Keep production uniform 0.55."
        )
    else:
        lines.append(
            f"Best variant `{vinfo['best_variant']}` posts a {vinfo['delta_hit_pp']:+.2f}pp "
            "lift but fails one of the absolute SHIP bars (hit > 75% AND buy_sharpe > 1.7). "
            "Not enough to justify added complexity in the BUY gate."
        )

    path = OUT_DIR / "exp112_findings.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    tier_map = _load_tier_map()
    per_ticker: list[dict] = []
    for tk in TICKERS:
        tier = tier_map.get(tk, "TIER_B")
        r = evaluate_ticker(tk, tier)
        if r is not None:
            per_ticker.append(r)
    if not per_ticker:
        print("No tickers evaluated successfully.", flush=True)
        return 1

    variants = [evaluate_variant(name, thresh, per_ticker)
                for name, thresh in VARIANTS.items()]

    verdict, vinfo = decide_verdict(variants)

    print("\n" + "=" * 70, flush=True)
    print(f"exp112 variants pooled (W6)", flush=True)
    for v in variants:
        p = v["pooled"]
        hit = f"{p['hit']:.4f}" if p["hit"] is not None else "—"
        bs = f"{p['buy_sharpe']:.2f}" if p["buy_sharpe"] is not None else "—"
        print(f"  {v['variant']:24s}: n={p['n_buys']:4d} hit={hit} buy_sharpe={bs}", flush=True)
    print(f"\nVERDICT: {verdict}", flush=True)
    print(f"  best={vinfo['best_variant']} hit={vinfo['best_hit']:.4f} "
          f"delta_vs_baseline={vinfo['delta_hit_pp']:+.2f}pp", flush=True)
    print("=" * 70, flush=True)

    # JSON-safe per-ticker (drop numpy arrays)
    pt_safe = [{"ticker": r["ticker"], "tier": r["tier"], "n_valid": r["n_valid"]}
               for r in per_ticker]
    out = {
        "experiment": "exp112",
        "verdict": verdict,
        "verdict_info": vinfo,
        "window": "W6",
        "tickers": TICKERS,
        "horizon_days": HORIZON_20D,
        "variants": variants,
        "per_ticker": pt_safe,
        "notes": (
            "Stacked OOF probabilities reuse the exp99 PurgedTimeSeriesSplit "
            "meta-LogReg over production 5d + 20d GBMs. buy_sharpe is an "
            "informational mean/std × √(252/20) on overlapping 20d windows; not "
            "a portfolio Sharpe. exp99 ticker subset lacks TIER_D, so V3/V4 "
            "cannot validate TIER_D thresholds."
        ),
    }

    json_path = OUT_DIR / "exp112_results.json"
    json_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    md_path = write_findings(variants, verdict, vinfo, per_ticker)
    print(f"Wrote {json_path}", flush=True)
    print(f"Wrote {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
