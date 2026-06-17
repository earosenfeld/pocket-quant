"""Trace VIX<20 exposure days in 2022 and monthly portfolio return for 6c4618b1."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))

import yfinance as yf

# Download VIX and TQQQ 2022
print("Fetching VIX 2022...", flush=True)
vix = yf.download("^VIX", start="2022-01-01", end="2022-12-31", auto_adjust=True, progress=False)
vix_close = vix["Close"].squeeze()
if hasattr(vix_close.index, 'tz'):
    try:
        vix_close.index = vix_close.index.tz_localize(None)
    except Exception:
        pass

print("Fetching TQQQ 2022...", flush=True)
tqqq = yf.download("TQQQ", start="2022-01-01", end="2022-12-31", auto_adjust=True, progress=False)
tqqq_close = tqqq["Close"].squeeze()
if hasattr(tqqq_close.index, 'tz'):
    try:
        tqqq_close.index = tqqq_close.index.tz_localize(None)
    except Exception:
        pass
tqqq_ret = tqqq_close.pct_change().dropna()

# Count VIX<20 days
sub20 = (vix_close < 20).sum()
total = len(vix_close)
print(f"\nVIX<20 days in 2022: {sub20}/{total} ({sub20/total:.1%})", flush=True)

# Monthly breakdown
print("\nMonthly VIX stats and TQQQ returns (2022):", flush=True)
print(f"{'Month':<10} {'Avg VIX':>8} {'VIX<20 days':>12} {'TQQQ monthly ret':>18}", flush=True)
for m in range(1, 13):
    mask = vix_close.index.month == m
    vix_m = vix_close[mask]
    tqqq_m = tqqq_ret[tqqq_ret.index.month == m]
    avg_vix = vix_m.mean()
    sub20_m = (vix_m < 20).sum()
    tqqq_total = (1 + tqqq_m).prod() - 1 if len(tqqq_m) > 0 else float("nan")
    print(f"  {m:02d}       {avg_vix:8.1f} {sub20_m:12d} {tqqq_total:17.1%}", flush=True)

# Specific VIX<20 periods
print("\nVIX<20 periods in 2022 (consecutive days):", flush=True)
below20 = vix_close[vix_close < 20]
if not below20.empty:
    # Group consecutive dates
    dates = below20.index.to_list()
    groups = []
    g = [dates[0]]
    for d in dates[1:]:
        if (d - g[-1]).days <= 4:  # within a week = same period
            g.append(d)
        else:
            groups.append(g)
            g = [d]
    groups.append(g)
    for grp in groups:
        vix_vals = vix_close[grp].values
        tqqq_sub = tqqq_ret[(tqqq_ret.index >= grp[0]) & (tqqq_ret.index <= grp[-1])]
        tqqq_ret_period = (1 + tqqq_sub).prod() - 1 if len(tqqq_sub) > 0 else float("nan")
        print(f"  {grp[0].date()} to {grp[-1].date()}: {len(grp)} days, VIX avg={vix_vals.mean():.1f}, TQQQ={tqqq_ret_period:.1%}", flush=True)
else:
    print("  No VIX<20 days found in 2022!", flush=True)
