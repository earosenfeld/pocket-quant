"""
Signal attribution — for each BUY or SELL signal, identify which layers drove the decision.

SELL layers:
  ml_sell                : confidence_pct (P(up)×100) <= 42.0  (SELL_ML_THRESHOLD)
  trailing_stop_triggered: trailing_stop_status == "TRIGGERED"
  inst_exit              : inst_score <= -0.10
  composite_below_40     : composite_score < 40.0
  primary_driver         : strongest single layer (trailing_stop > inst_exit > composite > ml_sell)

BUY layers:
  inst_score_passed  : inst_score > 0.03  (production gate, exp8/exp11)
  ml_supported       : confidence_pct > 55.0  (above-noise model conviction)
  composite_above_50 : composite_score > 50.0
  primary_driver     : inst_score (always primary in production since it is the mandatory gate)
"""

SELL_ML_THRESHOLD_PCT = 42.0    # confidence_pct <= this → ML says SELL (matches SELL_ML_THRESHOLD in runner.py)
INST_EXIT_THRESHOLD = -0.10     # inst_score <= this → institutional sentiment exiting
COMPOSITE_SELL_THRESHOLD = 40.0 # composite_score < this → composite supports SELL
INST_BUY_THRESHOLD = 0.03       # inst_score > this → inst supports BUY (production gate)
ML_BUY_THRESHOLD_PCT = 55.0     # confidence_pct > this → ML conviction above noise floor


def attribute_sell(signal_dict: dict) -> dict:
    """
    Return attribution flags for a SELL or SELL_REVIEW signal.

    Works on the serialized signal dict (keys: confidence_pct, trailing_stop_status,
    inst_score, composite_score).  Missing keys default to neutral (non-triggering) values.

    Returns:
        {ml_sell, trailing_stop_triggered, inst_exit, composite_below_40, primary_driver}
    """
    conf = signal_dict.get("confidence_pct")
    ml_sell = (conf if conf is not None else 50.0) <= SELL_ML_THRESHOLD_PCT

    trailing_stop_triggered = signal_dict.get("trailing_stop_status") == "TRIGGERED"

    inst = signal_dict.get("inst_score")
    inst_exit = (inst if inst is not None else 0.0) <= INST_EXIT_THRESHOLD

    comp = signal_dict.get("composite_score")
    composite_below_40 = (comp if comp is not None else 50.0) < COMPOSITE_SELL_THRESHOLD

    # primary_driver: highest-priority single layer that fired
    if trailing_stop_triggered:
        primary = "trailing_stop"
    elif inst_exit:
        primary = "inst_exit"
    elif composite_below_40:
        primary = "composite_below_40"
    elif ml_sell:
        primary = "ml_sell"
    else:
        primary = "none"

    return {
        "ml_sell": ml_sell,
        "trailing_stop_triggered": trailing_stop_triggered,
        "inst_exit": inst_exit,
        "composite_below_40": composite_below_40,
        "primary_driver": primary,
    }


def attribute_buy(signal_dict: dict) -> dict:
    """
    Return attribution flags for a BUY signal.

    In production, inst_score is the mandatory primary gate (exp8/exp11).
    ml_supported and composite_above_50 are informational supporting layers.

    Returns:
        {inst_score_passed, ml_supported, composite_above_50, primary_driver}
    """
    inst = signal_dict.get("inst_score")
    inst_score_passed = (inst if inst is not None else 0.0) > INST_BUY_THRESHOLD

    conf = signal_dict.get("confidence_pct")
    ml_supported = (conf if conf is not None else 50.0) > ML_BUY_THRESHOLD_PCT

    comp = signal_dict.get("composite_score")
    composite_above_50 = (comp if comp is not None else 50.0) > 50.0

    # primary_driver: inst_score is the production gate; ml and composite are informational
    if inst_score_passed:
        primary = "inst_score"
    elif ml_supported:
        primary = "ml_supported"
    elif composite_above_50:
        primary = "composite_above_50"
    else:
        primary = "none"

    return {
        "inst_score_passed": inst_score_passed,
        "ml_supported": ml_supported,
        "composite_above_50": composite_above_50,
        "primary_driver": primary,
    }
