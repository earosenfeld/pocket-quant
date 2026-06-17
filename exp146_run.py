"""exp146 runner — Reddit WSB/stocks/investing mention signal."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from reddit_signal import (
    build_mention_panel,
    compute_zscore_and_ratio,
    backtest_reddit_signal,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("exp146")

ROOT = Path(__file__).parent
OUT = ROOT / "output"


def _collect_tickers() -> list[str]:
    uni = yaml.safe_load((ROOT / "universe.yaml").read_text())
    tickers: set[str] = set()
    for acc in uni.get("accounts", {}).values():
        for t in acc.get("tickers", []) or []:
            tickers.add(t)
        for t in acc.get("current_holdings", []) or []:
            tickers.add(t)
    for t in uni.get("watchlist", []) or []:
        tickers.add(t)
    # filter to alpha-only, drop CVR/CUSIP nonsense
    tickers = {t for t in tickers if t.isalpha() and 1 <= len(t) <= 5}
    # add SPY/QQQ (popular WSB tickers) so the panel densifies
    tickers.update({"SPY", "QQQ", "TSLA", "NVDA", "AMD", "AAPL", "GME", "AMC", "PLTR", "META"})
    return sorted(tickers)


def main() -> dict:
    tickers = _collect_tickers()
    log.info("universe: %d tickers", len(tickers))

    # high-volume tickers to densify via search
    search_extras = ["TSLA", "NVDA", "AMD", "AAPL", "GME", "PLTR", "AMC", "META",
                     "AMZN", "MSFT", "INTC", "BABA", "PYPL", "SHOP"]

    panel, meta = build_mention_panel(
        tickers,
        subreddits=("wallstreetbets", "stocks", "investing"),
        use_cache=True,
        search_extras=search_extras,
    )
    log.info("meta: %s", meta)
    if panel.empty:
        result = {"verdict": "INCONCLUSIVE", "reason": "no posts/mentions collected", "meta": meta}
        (OUT / "exp146_results.json").write_text(json.dumps(result, indent=2, default=str))
        return result

    panel_z = compute_zscore_and_ratio(panel, window=30)
    log.info("panel_z rows: %d", len(panel_z))

    # Try a few thresholds
    runs = {}
    for z_t, b_t in [(1.5, 0.55), (2.0, 0.6), (2.5, 0.6)]:
        key = f"z{z_t}_b{b_t}"
        log.info("backtest %s ...", key)
        res = backtest_reddit_signal(panel_z, z_thresh=z_t, bull_thresh=b_t)
        # strip the big csv before saving
        res.pop("_fwd_df_csv", None)
        runs[key] = res

    payload = {
        "meta": meta,
        "n_universe": len(tickers),
        "panel_summary": {
            "rows": len(panel),
            "rows_with_z": int(panel_z["z"].notna().sum()),
            "tickers_in_panel": panel["ticker"].nunique(),
            "date_min": str(panel["date"].min()) if not panel.empty else None,
            "date_max": str(panel["date"].max()) if not panel.empty else None,
        },
        "runs": runs,
    }
    (OUT / "exp146_results.json").write_text(json.dumps(payload, indent=2, default=str))
    log.info("wrote output/exp146_results.json")
    return payload


if __name__ == "__main__":
    main()
