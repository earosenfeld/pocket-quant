"""
exp241 — Per-ticker best-config deep-dive, REMAINING UNIVERSE = ETF/sleeve +
leftover single-names not covered by exp234/235/236/237.

Covered already (do NOT re-run here):
  exp234: NVDA MSFT AMZN
  exp235: META GOOGL AVGO AAPL
  exp236: TSLA AMD PLTR COST
  exp237: INTC JNJ BAC BA USB DG MMM PINS NIO ZM SHOP T BABA CVS PYPL DIS JD
          PATH TDOC ILMN POET SYRE INO EDIT SMTC INTL TSN WBD

This experiment closes the universe: the broad/sector/bond ETFs that make up the
account sleeves (Roth/Rollover/Inherited IRA + brokerage), plus the 3 leftover
illiquid single-name positions.

EXCLUDED by design (not per-ticker BUY-signal candidates):
  - Indices: ^VIX ^TNX ^IRX ^GSPC (market-health inputs, never BUY-gated)
  - CVRs: 000CVR000 111CVR111 (non-tradeable, filtered by ticker_utils)
  - PRVMF: open-end mutual fund (EOD NAV, no intraday OHLCV for the model)

HYPOTHESIS (stated up front per task): broad ETFs (VTI/VOO/QQQ/SCHD...) are
indices, and the production BUY gate is inst_score-driven on single names — so
we EXPECT little-to-no per-ticker ML edge for the ETFs. Where a ticker shows no
meaningful signal we document that honestly rather than forcing a config.

Method identical to exp234 (reliability-first OOS gate):
  - Grid per ticker: lookback {12,20,25,30} x 4 GBM hyperparam sets (16 configs),
    scored on W6 (2022-04→2025-04) BUY@0.55 only.
  - Production default reference = lookback 20yr + default GBM hyperparams.
  - Winner = highest W6 hit at n>=MIN_N; OOS-validated by re-training on PRE-W3
    (W3 absent from train) and evaluating on W3 (2019-04→2022-04).
  - Survival gate: W6 delta >= +1.0pp AND W3 delta >= +0.0pp, both at n>=MIN_N,
    and winner != default config. PROPOSED only — the operator reviews before applying.

Run: .venv/Scripts/python.exe exp241_etf_deepdive.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from data_pipeline import fetch_ohlcv, compute_features, get_feature_columns

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# --- Config ---
# ETF/sleeve tickers (account sleeves) + leftover single names. Ordered cheap-first
# (single names + sector ETFs are fast); broad ETFs last so a time-kill still covers
# the most informative names.
SINGLE_NAMES = ["PTON", "BAYRY", "XYZ"]
SECTOR_ETFS = ["XLK", "XLF", "XLE", "GLD", "UUP", "ARKK", "VGT"]
BROAD_ETFS = ["QQQ", "VTI", "VOO", "SCHG", "SCHD", "BND", "EDV", "EEM"]
TICKERS = SINGLE_NAMES + SECTOR_ETFS + BROAD_ETFS

HORIZON = 20
WARMUP_MONTHS = 14
RANDOM_STATE = 42
MIN_N = 30                  # min predictions above 0.55 for a hit-rate to be trustworthy
MIN_TRAIN_ROWS = 300
W6_DELTA_WIN = 1.0          # best must beat default by >=+1.00pp on W6 (selection)
W3_DELTA_HOLD = 0.0         # best must hold >= default on W3 (OOS validation)

LOOKBACKS = [12, 20, 25, 30]
DEFAULT_LOOKBACK = 20       # production TRAIN_LOOKBACK_YEARS

# A few discrete GBM hyperparam sets (same as exp234/exp235/exp236/exp237).
HP_SETS = {
    "default": dict(n_estimators=100, max_depth=3, learning_rate=0.10, subsample=1.0,
                    min_samples_split=2, min_samples_leaf=1),
    "shallow": dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                    min_samples_split=5, min_samples_leaf=3),
    "sparse":  dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.7,
                    min_samples_split=10, min_samples_leaf=5),
    "deep":    dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                    min_samples_split=5, min_samples_leaf=2),
}

# Window definitions.
W6_START, W6_END = "2022-04-01", "2025-04-01"
W3_START, W3_END = "2019-04-01", "2022-04-01"
W6_TRAIN_END = pd.Timestamp(W6_START)
W3_TRAIN_END = pd.Timestamp(W3_START)


def _train_start(train_end: pd.Timestamp, lookback: int) -> str:
    return (train_end - pd.DateOffset(years=lookback)).strftime("%Y-%m-%d")


# ── Data helpers (verbatim shape from exp234) ───────────────────────────────────

def build_matrix(ticker: str, window_start: str, window_end: str) -> pd.DataFrame | None:
    fetch_start = (pd.Timestamp(window_start) - pd.DateOffset(months=WARMUP_MONTHS)).strftime("%Y-%m-%d")
    last_err = None
    for attempt in range(3):  # 3-retry per task
        try:
            raw = fetch_ohlcv(ticker, fetch_start, window_end, use_cache=True)
            feat = compute_features(raw, horizon=HORIZON)
            feat = feat[feat.index >= pd.Timestamp(window_start)].copy()
            if len(feat) > HORIZON:
                feat = feat.iloc[:-HORIZON]
            return feat
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    print(f"  [{ticker}] fetch/feature failed after retries: {last_err}", flush=True)
    return None


def feat_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in ("Cluster", "Regime", "_fwd_sharpe", "_ticker")
        and not c.startswith("cluster")
    ]


def buy_hit(preds: np.ndarray, y: np.ndarray, thresh: float = 0.55) -> tuple[float | None, int]:
    mask = preds >= thresh
    n = int(mask.sum())
    hit = float(y[mask].mean()) if n > 0 else None
    return hit, n


def fit_eval(df_tr: pd.DataFrame, df_te: pd.DataFrame, params: dict) -> dict | None:
    if df_tr is None or df_te is None or len(df_tr) < MIN_TRAIN_ROWS or len(df_te) < 20:
        return None
    common = [c for c in feat_cols(df_tr) if c in feat_cols(df_te)]
    if not common:
        return None
    Xtr_raw = df_tr[common].to_numpy(dtype=np.float64)
    ytr = df_tr["Target"].to_numpy(dtype=np.float64)
    Xte_raw = df_te[common].to_numpy(dtype=np.float64)
    yte = df_te["Target"].to_numpy(dtype=np.float64)

    lo = np.percentile(Xtr_raw, 1, axis=0)
    hi = np.percentile(Xtr_raw, 99, axis=0)
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(np.clip(Xtr_raw, lo, hi))
    Xte = scaler.transform(np.clip(Xte_raw, lo, hi))

    gbm = GradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    gbm.fit(Xtr, ytr)
    preds = gbm.predict_proba(Xte)[:, 1]
    h, n = buy_hit(preds, yte)
    try:
        auc = float(roc_auc_score(yte, preds))
    except ValueError:
        auc = None
    return {
        "buy_hit_55": round(h, 4) if h is not None else None,
        "buy_n_55": n,
        "auc": round(auc, 4) if auc is not None else None,
        "n_train": int(len(ytr)),
    }


def slice_lookback(df_full: pd.DataFrame, train_end: pd.Timestamp, lookback: int) -> pd.DataFrame:
    start = train_end - pd.DateOffset(years=lookback)
    return df_full[df_full.index >= start].copy()


def run_ticker(ticker: str) -> dict | None:
    t0 = time.time()
    print(f"\n[{ticker}] building matrices", flush=True)
    w6_train_full = build_matrix(ticker, _train_start(W6_TRAIN_END, max(LOOKBACKS)), W6_START)
    w6_test = build_matrix(ticker, W6_START, W6_END)
    w3_train_full = build_matrix(ticker, _train_start(W3_TRAIN_END, max(LOOKBACKS)), W3_START)
    w3_test = build_matrix(ticker, W3_START, W3_END)
    if any(x is None for x in (w6_train_full, w6_test, w3_train_full, w3_test)):
        print(f"[{ticker}] matrix build failed — skip", flush=True)
        return {"ticker": ticker, "skipped": "matrix_build_failed"}

    grid = []
    for lb in LOOKBACKS:
        df_tr = slice_lookback(w6_train_full, W6_TRAIN_END, lb)
        for hp_name, hp in HP_SETS.items():
            r = fit_eval(df_tr, w6_test, hp)
            if r is None:
                continue
            entry = {"lookback": lb, "hp": hp_name, **r}
            grid.append(entry)
            print(f"  [{ticker}/W6] lb={lb} hp={hp_name} "
                  f"hit={r['buy_hit_55']} n={r['buy_n_55']} rows={r['n_train']}", flush=True)

    if not grid:
        print(f"[{ticker}] empty W6 grid — insufficient data, skip", flush=True)
        return {"ticker": ticker, "skipped": "insufficient_data"}

    def_w6 = next((g for g in grid if g["lookback"] == DEFAULT_LOOKBACK and g["hp"] == "default"), None)
    df_tr_w3_def = slice_lookback(w3_train_full, W3_TRAIN_END, DEFAULT_LOOKBACK)
    def_w3 = fit_eval(df_tr_w3_def, w3_test, HP_SETS["default"])

    eligible = [g for g in grid if g["buy_hit_55"] is not None and g["buy_n_55"] >= MIN_N]
    best = max(eligible, key=lambda g: g["buy_hit_55"]) if eligible else None

    best_w3 = None
    if best is not None:
        df_tr_w3 = slice_lookback(w3_train_full, W3_TRAIN_END, best["lookback"])
        best_w3 = fit_eval(df_tr_w3, w3_test, HP_SETS[best["hp"]])

    def hit(x):
        return x["buy_hit_55"] if x and x.get("buy_hit_55") is not None else None

    w6_delta = w3_delta = None
    survivor = False
    if best and def_w6 and hit(best) is not None and hit(def_w6) is not None:
        w6_delta = round((hit(best) - hit(def_w6)) * 100, 2)
    if best_w3 and def_w3 and hit(best_w3) is not None and hit(def_w3) is not None:
        w3_delta = round((hit(best_w3) - hit(def_w3)) * 100, 2)
    if (w6_delta is not None and w3_delta is not None
            and best_w3 and best_w3["buy_n_55"] >= MIN_N and def_w3 and def_w3["buy_n_55"] >= MIN_N
            # W6 baseline must also be trustworthy (n>=MIN_N): a sub-MIN_N default
            # baseline makes the W6 delta meaningless (concentration-noise trap, exp228).
            and def_w6 and def_w6.get("buy_n_55", 0) >= MIN_N
            and best and best["buy_n_55"] >= MIN_N):
        survivor = (w6_delta >= W6_DELTA_WIN) and (w3_delta >= W3_DELTA_HOLD)

    is_default_cfg = bool(best and best["lookback"] == DEFAULT_LOOKBACK and best["hp"] == "default")
    if is_default_cfg:
        survivor = False

    # "no meaningful signal" flag: default config fires < MIN_N buys on W6 (the gate
    # almost never triggers) → the ETF/name carries no usable per-ticker BUY signal.
    no_signal = bool(def_w6 is None or def_w6.get("buy_n_55", 0) < MIN_N)

    if best:
        print(f"[{ticker}] best=lb{best['lookback']}/{best['hp']} W6Δ={w6_delta}pp W3Δ={w3_delta}pp "
              f"SURVIVOR={survivor} no_signal={no_signal} ({time.time()-t0:.0f}s)", flush=True)
    else:
        print(f"[{ticker}] no eligible best (no_signal={no_signal}) ({time.time()-t0:.0f}s)", flush=True)

    return {
        "ticker": ticker,
        "default_w6": def_w6,
        "default_w3": def_w3,
        "best": best,
        "best_w3": best_w3,
        "w6_delta_pp": w6_delta,
        "w3_delta_pp": w3_delta,
        "best_is_default": is_default_cfg,
        "no_signal": no_signal,
        "survivor": survivor,
        "grid": grid,
    }


def proposed_config(r: dict) -> dict:
    b = r["best"]
    hp = dict(HP_SETS[b["hp"]])
    return {
        "lookback_years": b["lookback"],
        "n_estimators": hp["n_estimators"],
        "max_depth": hp["max_depth"],
        "learning_rate": hp["learning_rate"],
        "subsample": hp["subsample"],
        "min_samples_split": hp["min_samples_split"],
        "min_samples_leaf": hp["min_samples_leaf"],
        "_hp_set": b["hp"],
    }


def write_outputs(results: list[dict]) -> None:
    (OUT / "exp241_results.json").write_text(
        json.dumps({"results": results,
                    "config": {"lookbacks": LOOKBACKS, "hp_sets": HP_SETS,
                               "min_n": MIN_N, "w6_delta_win": W6_DELTA_WIN,
                               "w3_delta_hold": W3_DELTA_HOLD,
                               "tickers": TICKERS}}, indent=2),
        encoding="utf-8",
    )

    scored = [r for r in results if "skipped" not in r]
    survivors = [r for r in scored if r["survivor"]]
    proposed = {r["ticker"]: proposed_config(r) for r in survivors}
    (OUT / "exp241_proposed.json").write_text(json.dumps(proposed, indent=2), encoding="utf-8")

    def hh(x):
        return f"{x['buy_hit_55']:.4f}" if x and x.get("buy_hit_55") is not None else "n/a"

    def nn(x):
        return str(x["buy_n_55"]) if x and x.get("buy_n_55") is not None else "—"

    skipped = [r for r in results if "skipped" in r]
    no_sig = [r for r in scored if r.get("no_signal")]

    L = ["# exp241 — Per-Ticker Best-Config Deep-Dive (REMAINING UNIVERSE: ETF/sleeve + leftovers)", ""]
    verdict = "SHIP" if survivors else "NO-SHIP"
    L += [f"**VERDICT: {verdict}** — {len(survivors)} of {len(scored)} scored tickers beat the "
          "production default on BOTH W6 and W3. Universe per-ticker deep-dive coverage is now "
          "COMPLETE (exp234/235/236/237 + exp241).", ""]
    L += [
        "## Scope",
        "",
        f"- Tickers scored: {', '.join(r['ticker'] for r in scored)} ({len(scored)} of {len(TICKERS)} attempted).",
        "- Single names: PTON, BAYRY, XYZ. ETFs: sector (XLK/XLF/XLE/GLD/UUP/ARKK/VGT) + "
        "broad/bond (QQQ/VTI/VOO/SCHG/SCHD/BND/EDV/EEM).",
        "- **Excluded by design** (not per-ticker BUY candidates): indices ^VIX/^TNX/^IRX/^GSPC, "
        "CVRs 000CVR000/111CVR111, mutual fund PRVMF (EOD-NAV, no intraday OHLCV).",
        "",
        "## Method",
        "",
        f"- Grid per ticker: lookback {LOOKBACKS} x HP sets {list(HP_SETS)} (16 configs), "
        "scored on W6 BUY@0.55 only.",
        f"- Production default reference = lookback {DEFAULT_LOOKBACK}yr + default GBM hyperparams.",
        f"- Winner = highest W6 hit at n>={MIN_N}; OOS-validated by re-training on PRE-W3 "
        "(W3 absent from train) and evaluating on W3.",
        f"- Survival gate (reliability-first): W6 delta >= +{W6_DELTA_WIN:.1f}pp AND "
        f"W3 delta >= +{W3_DELTA_HOLD:.1f}pp, both at n>={MIN_N}, and winner != default config.",
        f"- Features/scaling identical to exp234 (winsor 1/99 + RobustScaler, {HORIZON}d target). "
        "yfinance cached + 3-retry. No W3 leakage into selection.",
        "",
        "## Per-Ticker Summary",
        "",
        "| Ticker | default W6 hit (n) | best cfg | best W6 hit (n) | W6 Δpp | default W3 hit (n) | best W3 hit (n) | W3 Δpp | signal? | survives? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in scored:
        b = r["best"]
        cfg = f"lb{b['lookback']}/{b['hp']}" if b else "—"
        w6d = f"{r['w6_delta_pp']:+.2f}" if r["w6_delta_pp"] is not None else "—"
        w3d = f"{r['w3_delta_pp']:+.2f}" if r["w3_delta_pp"] is not None else "—"
        sig = "weak/none" if r.get("no_signal") else "yes"
        L.append(
            f"| {r['ticker']} | {hh(r['default_w6'])} ({nn(r['default_w6'])}) | {cfg} | "
            f"{hh(b)} ({nn(b)}) | {w6d} | "
            f"{hh(r['default_w3'])} ({nn(r['default_w3'])}) | {hh(r['best_w3'])} ({nn(r['best_w3'])}) | "
            f"{w3d} | {sig} | {'**YES**' if r['survivor'] else 'no'} |"
        )

    L += ["", "## Recommended Per-Ticker Configs", ""]
    if survivors:
        for r in survivors:
            p = proposed_config(r)
            L.append(
                f"- **{r['ticker']}**: lookback={p['lookback_years']}yr, hp={p['_hp_set']} "
                f"(n_est={p['n_estimators']}, depth={p['max_depth']}, lr={p['learning_rate']}, "
                f"sub={p['subsample']}) — W6 {r['w6_delta_pp']:+.2f}pp / W3 {r['w3_delta_pp']:+.2f}pp."
            )
        L += ["", "See `output/exp241_proposed.json`. **Do NOT auto-apply — the operator reviews "
              "(same as exp63/exp234).**"]
    else:
        L += ["None. No remaining-universe ticker beat the default on BOTH windows at n>=%d. "
              "Consistent with the hypothesis: the broad/sector ETFs are indices with little "
              "per-ticker ML edge, and the production BUY gate is inst_score-driven on single "
              "names anyway — these ETFs are not BUY-gated in production." % MIN_N]

    if no_sig:
        L += ["", "## No / weak per-ticker BUY signal", "",
              "These tickers fire <%d BUY@0.55 predictions under the default config on W6 — the "
              "0.55 gate almost never triggers, so there is no usable per-ticker signal to tune. "
              "This is the EXPECTED outcome for broad index ETFs (documented honestly, not forced):" % MIN_N]
        for r in no_sig:
            L.append(f"- {r['ticker']}: default W6 fires n={nn(r['default_w6'])} buys.")

    if skipped:
        L += ["", "## Skipped (data unavailable)", ""]
        for r in skipped:
            L.append(f"- {r['ticker']}: {r['skipped']}.")

    L += ["", "## Caveats", "",
          "- Single W6 selection window + single W3 OOS window; BUY@0.55 hit on overlapping 20d "
          "targets, not portfolio Sharpe.",
          "- Most ETFs IPO'd post-2000 (SCHD 2011, ARKK 2014, EDV/BND 2007, VOO 2010), so the "
          "25/30yr lookbacks equal max-available history for them.",
          "- exp187 invariant: per-ticker ML hyperparams/lookbacks do NOT move the strategy_backtest "
          "harness (it uses `_trailing_ml_proxy`) — impact is on the live runner.py per-ticker model.",
          "- ETFs are not inst_score BUY-gated in production; a per-ticker ML config for them would "
          "only matter if ETFs were ever added to the ML-gated BUY path.",
          ""]

    (OUT / "exp241_findings.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nWrote findings ({len(survivors)} survivors, {len(no_sig)} weak-signal, "
          f"{len(skipped)} skipped). Verdict={verdict}", flush=True)


def main() -> None:
    print(f"exp241: remaining-universe deep-dive {TICKERS}", flush=True)
    results: list[dict] = []
    for t in TICKERS:
        try:
            r = run_ticker(t)
        except Exception as e:  # noqa: BLE001
            print(f"[{t}] ERROR: {e}", flush=True)
            r = {"ticker": t, "skipped": f"error:{e}"}
        if r is not None:
            results.append(r)
            (OUT / "exp241_results.json").write_text(
                json.dumps({"results": results, "partial": True}, indent=2), encoding="utf-8")
    if not results:
        print("No results.", flush=True)
        return
    write_outputs(results)
    scored = [r for r in results if "skipped" not in r]
    n_surv = sum(r.get("survivor", False) for r in scored)
    print(f"\n{'='*60}\nDONE: {n_surv}/{len(scored)} configs beat default OOS "
          f"({len(scored)} tickers covered)", flush=True)


if __name__ == "__main__":
    main()
