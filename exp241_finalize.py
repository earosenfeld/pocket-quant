"""Finalize exp241 outputs from the (possibly partial) results checkpoint.

Used if the main run is time-killed before its own write_outputs() at the end.
Loads output/exp241_results.json and regenerates findings.md + proposed.json
from whatever tickers completed.
"""
import json
from pathlib import Path

import exp241_etf_deepdive as exp

results = json.load(open(Path("output/exp241_results.json")))["results"]

# Recompute the survivor flag with the tightened gate (W6 default baseline must
# also be n>=MIN_N, else the W6 delta is meaningless — concentration-noise trap).
N = exp.MIN_N
for r in results:
    if "skipped" in r:
        continue
    b, def_w6, def_w3, best_w3 = r.get("best"), r.get("default_w6"), r.get("default_w3"), r.get("best_w3")
    w6d, w3d = r.get("w6_delta_pp"), r.get("w3_delta_pp")
    ok = (w6d is not None and w3d is not None and b and def_w6 and def_w3 and best_w3
          and b.get("buy_n_55", 0) >= N and def_w6.get("buy_n_55", 0) >= N
          and def_w3.get("buy_n_55", 0) >= N and best_w3.get("buy_n_55", 0) >= N
          and not r.get("best_is_default"))
    r["survivor"] = bool(ok and w6d >= exp.W6_DELTA_WIN and w3d >= exp.W3_DELTA_HOLD)

exp.write_outputs(results)
scored = [r for r in results if "skipped" not in r]
print(f"Finalized from {len(scored)} scored tickers: {[r['ticker'] for r in scored]}")
