"""
Feature enrichment for the per-ticker ML pipeline (exp40).

Adds proven-IC signal layers to the ML feature matrix so the model can learn
non-linear combinations of price/technical features with fundamental signals:

  - sig_inst_score      13F institutional sentiment (PIT-safe time series)
  - sig_form4_score     insider open-market buying intensity (PIT-safe)
  - sig_earnings_dir    earnings-surprise direction (+1 bullish / 0 / -1 bearish)
  - sig_sector_mom_rank ticker's sector relative-momentum rank (1=strongest)

All enrichment is OPT-IN behind ``enable_signal_features``. Default is False so
the production pipeline is unaffected until the experiment proves a lift.

PIT safety
----------
``sig_inst_score`` and ``sig_form4_score`` accept (ticker, date) lookups that are
point-in-time safe (the upstream modules apply filing lag). They are merged with
an as-of (backward-fill) join so each row only sees data visible on that date.

``sig_earnings_dir`` and ``sig_sector_mom_rank`` are passed as caller-supplied
scalars (broadcast across the ticker's rows). The CALLER is responsible for PIT
correctness of those scalars — there is no historical-revision feed for analyst
estimates or sector snapshots, so they are intended for live (signal-mode) use,
not for historical backtests.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Canonical column names the model will see. Kept stable so get_feature_columns
# in data_pipeline.py picks them up automatically.
SIGNAL_FEATURE_COLUMNS = [
    "sig_inst_score",
    "sig_form4_score",
    "sig_earnings_dir",
    "sig_sector_mom_rank",
]

# Neutral fill for missing data — model reads "no information" rather than NaN.
_NEUTRAL = 0.0


def get_signal_feature_columns() -> list[str]:
    """Return the canonical list of enrichment feature column names."""
    return list(SIGNAL_FEATURE_COLUMNS)


def _normalize_lookup(lookup: Optional[dict], ticker: str) -> dict[str, float]:
    """Extract a {date_str: value} map for ``ticker`` from a (ticker,date) lookup.

    Accepts either tuple keys ``(ticker, 'YYYY-MM-DD')`` (inst_score_lookup /
    form4_signal style) or pipe-string keys ``'TICKER|YYYY-MM-DD'`` (exp12 cache
    style). Unknown key shapes are skipped.
    """
    if not lookup:
        return {}
    tk = ticker.upper()
    out: dict[str, float] = {}
    for key, val in lookup.items():
        if isinstance(key, tuple) and len(key) == 2:
            k_tk, k_date = key
        elif isinstance(key, str) and "|" in key:
            k_tk, k_date = key.split("|", 1)
        else:
            continue
        if str(k_tk).upper() == tk:
            try:
                out[str(k_date)] = float(val)
            except (TypeError, ValueError):
                continue
    return out


def _asof_series(date_map: dict[str, float], index: pd.Index) -> pd.Series:
    """Build a backward-filled Series aligned to ``index`` from a date->value map.

    Each row gets the most recent value visible on or before that row's date.
    Rows before the first known value get the neutral fill.
    """
    if not date_map:
        return pd.Series(_NEUTRAL, index=index)
    src = pd.Series(date_map)
    src.index = pd.to_datetime(src.index)
    src = src.sort_index()
    aligned = src.reindex(src.index.union(index)).ffill()
    return aligned.reindex(index).fillna(_NEUTRAL)


def enrich_features(
    df: pd.DataFrame,
    ticker: str,
    *,
    enable_signal_features: bool = False,
    inst_lookup: Optional[dict] = None,
    form4_lookup: Optional[dict] = None,
    earnings_dir: Optional[float] = None,
    sector_mom_rank: Optional[float] = None,
) -> pd.DataFrame:
    """Append signal-layer feature columns to a technical feature matrix.

    Args:
        df: feature matrix from ``data_pipeline.compute_features``.
        ticker: stock symbol the matrix belongs to.
        enable_signal_features: master opt-in flag. When False the frame is
            returned unchanged (no new columns) — safe production default.
        inst_lookup: (ticker, date) -> inst_score map. PIT-safe time series.
        form4_lookup: (ticker, date) -> form4_score map. PIT-safe time series.
        earnings_dir: scalar earnings-surprise direction (+1/0/-1), broadcast.
        sector_mom_rank: scalar sector momentum rank, broadcast.

    Returns:
        The frame with ``SIGNAL_FEATURE_COLUMNS`` appended when the flag is set;
        otherwise the original frame unmodified.
    """
    if not enable_signal_features:
        return df

    enriched = df.copy()

    inst_map = _normalize_lookup(inst_lookup, ticker)
    form4_map = _normalize_lookup(form4_lookup, ticker)

    enriched["sig_inst_score"] = _asof_series(inst_map, enriched.index).values
    enriched["sig_form4_score"] = _asof_series(form4_map, enriched.index).values
    enriched["sig_earnings_dir"] = (
        _NEUTRAL if earnings_dir is None else float(earnings_dir)
    )
    enriched["sig_sector_mom_rank"] = (
        _NEUTRAL if sector_mom_rank is None else float(sector_mom_rank)
    )

    n_inst = int((enriched["sig_inst_score"] != _NEUTRAL).sum())
    n_form4 = int((enriched["sig_form4_score"] != _NEUTRAL).sum())
    logger.info(
        "[ENRICH] %s — %d rows, inst non-neutral=%d form4 non-neutral=%d",
        ticker, len(enriched), n_inst, n_form4,
    )
    return enriched
