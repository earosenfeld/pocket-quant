"""
Live-data calibration refit for per-ticker ML model confidence scores.

Reads output/live_signal_performance.json (produced by live_signal_tracker.py),
pairs each BUY signal's confidence_pct with its realized 5d-forward hit (0/1),
fits an isotonic regression, and writes output/live_calibration.json.

If n_samples >= 100, also saves the fitted calibrator to output/live_calibrator.pkl
for use in inference.

JSON schema (output/live_calibration.json):
  n_samples        : int   — number of (conf, hit) pairs used
  brier_score      : float or null
  reliability_table: list of {decile, conf_lo, conf_hi, n, actual_hit_rate}
  isotonic_curve_points: list of {confidence_pct, predicted_prob}
  fit_timestamp    : ISO-8601 string
"""

import json
import math
import pathlib
import pickle
from datetime import datetime, timezone
from typing import Optional

OUTPUT_DIR = pathlib.Path("output")
PERF_PATH = OUTPUT_DIR / "live_signal_performance.json"
CALIB_PATH = OUTPUT_DIR / "live_calibration.json"
CALIBRATOR_PKL = OUTPUT_DIR / "live_calibrator.pkl"

MIN_SAMPLES_FOR_PICKLE = 100
N_CURVE_POINTS = 21  # 0, 5, 10, … 100
N_DECILES = 10


def _load_signal_pairs(perf_path: pathlib.Path = PERF_PATH) -> list[tuple[float, int]]:
    """
    Return (confidence_pct, hit) pairs from raw_signals in live_signal_performance.json.
    hit=1 if 5d return > 0 else 0.  Skips records with missing conf or return.
    """
    if not perf_path.exists():
        return []
    try:
        data = json.loads(perf_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    pairs: list[tuple[float, int]] = []
    for rec in data.get("raw_signals", []):
        conf = rec.get("confidence_pct")
        r5 = rec.get("return_5d")
        if conf is None or r5 is None:
            continue
        try:
            conf = float(conf)
            r5 = float(r5)
        except (TypeError, ValueError):
            continue
        hit = 1 if r5 > 0 else 0
        pairs.append((conf, hit))
    return pairs


def _brier_score(probs: list[float], hits: list[int]) -> float:
    """Mean squared error between predicted probabilities and binary outcomes."""
    n = len(probs)
    if n == 0:
        return float("nan")
    return sum((p - h) ** 2 for p, h in zip(probs, hits)) / n


def _reliability_table(
    confs: list[float],
    hits: list[int],
    n_deciles: int = N_DECILES,
) -> list[dict]:
    """
    Partition confidence_pct into equal-width buckets (0-10%, 10-20%, …, 90-100%]
    and compute actual hit rate per bucket.
    """
    bucket_width = 100.0 / n_deciles
    rows: list[dict] = []
    for i in range(n_deciles):
        lo = i * bucket_width
        hi = (i + 1) * bucket_width
        label = f"{int(lo)}-{int(hi)}%"
        bucket_confs = [c for c, h in zip(confs, hits) if lo <= c < hi]
        bucket_hits = [h for c, h in zip(confs, hits) if lo <= c < hi]
        n = len(bucket_confs)
        hit_rate = sum(bucket_hits) / n if n > 0 else None
        rows.append({
            "decile": label,
            "conf_lo": lo,
            "conf_hi": hi,
            "n": n,
            "actual_hit_rate": round(hit_rate, 4) if hit_rate is not None else None,
        })
    return rows


def fit_live_calibration(
    perf_path: pathlib.Path = PERF_PATH,
    calib_path: pathlib.Path = CALIB_PATH,
    calibrator_pkl: pathlib.Path = CALIBRATOR_PKL,
) -> dict:
    """
    Core fit routine.  Returns the calibration dict that is also written to calib_path.
    No-ops gracefully when n_samples == 0.
    """
    pairs = _load_signal_pairs(perf_path)
    n = len(pairs)

    if n == 0:
        result = {
            "n_samples": 0,
            "brier_score": None,
            "reliability_table": [],
            "isotonic_curve_points": [],
            "fit_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        calib_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    confs = [p[0] for p in pairs]
    hits = [p[1] for p in pairs]

    # Fit isotonic regression: confidence_pct -> P(hit)
    from sklearn.isotonic import IsotonicRegression  # noqa: PLC0415
    ir = IsotonicRegression(out_of_bounds="clip", increasing=True)
    ir.fit(confs, hits)

    # Predicted probabilities for each sample (for Brier score)
    pred_probs = ir.predict(confs).tolist()
    brier = _brier_score(pred_probs, hits)

    # Isotonic curve sampled at N_CURVE_POINTS evenly spaced in [0, 100]
    curve_xs = [i * (100.0 / (N_CURVE_POINTS - 1)) for i in range(N_CURVE_POINTS)]
    curve_ys = ir.predict(curve_xs).tolist()
    isotonic_curve = [
        {"confidence_pct": round(x, 1), "predicted_prob": round(y, 4)}
        for x, y in zip(curve_xs, curve_ys)
    ]

    reliability = _reliability_table(confs, hits)

    result = {
        "n_samples": n,
        "brier_score": round(brier, 6),
        "reliability_table": reliability,
        "isotonic_curve_points": isotonic_curve,
        "fit_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    calib_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if n >= MIN_SAMPLES_FOR_PICKLE:
        with open(calibrator_pkl, "wb") as f:
            pickle.dump(ir, f, protocol=pickle.HIGHEST_PROTOCOL)

    return result


def load_live_calibrator(
    calibrator_pkl: pathlib.Path = CALIBRATOR_PKL,
) -> Optional[object]:
    """Load pickled calibrator if it exists, else None."""
    if not calibrator_pkl.exists():
        return None
    with open(calibrator_pkl, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    import sys
    OUTPUT_DIR.mkdir(exist_ok=True)
    result = fit_live_calibration()
    n = result["n_samples"]
    bs = result["brier_score"]
    print(f"Live calibration fit: n={n}, brier_score={bs}")
    if n == 0:
        print("  No signal pairs available yet — wrote empty calibration.")
    else:
        print(f"  Wrote {CALIB_PATH}")
        if n >= MIN_SAMPLES_FOR_PICKLE:
            print(f"  Saved calibrator to {CALIBRATOR_PKL}")
    sys.exit(0)
