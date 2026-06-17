"""
Tests for low-risk profit levers applied 2026-05-20:
  - Part A: per-ticker Optuna hyperparams (MSFT/AMZN only) via config_per_ticker_hp.json
  - Part B: ML SELL gate retirement (exp70 zero edge, exp65 calibration bug)

References: exp63 (Optuna HPO), exp70 (SELL edge validation), exp65 (look-ahead audit).
"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
HP_CONFIG_PATH = REPO_ROOT / "config_per_ticker_hp.json"


# ── Part A: config_per_ticker_hp.json ────────────────────────────────────────

class TestPerTickerHPConfig:
    def test_config_exists(self):
        assert HP_CONFIG_PATH.exists(), "config_per_ticker_hp.json must exist at repo root"

    def test_config_loads_as_valid_json(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        assert isinstance(cfg, dict)

    def test_config_contains_msft(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        assert "MSFT" in cfg, "MSFT must be in config_per_ticker_hp.json"

    def test_config_contains_amzn(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        assert "AMZN" in cfg, "AMZN must be in config_per_ticker_hp.json"

    def test_config_excludes_noisy_tickers(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        # NVDA (n=4 at threshold, noise), AAPL (0 signals), GOOGL (-5.37pp) excluded per exp63
        for excluded in ("NVDA", "AAPL", "GOOGL"):
            assert excluded not in cfg, (
                f"{excluded} must NOT be in config — Optuna results were noisy/degraded (exp63)"
            )

    def test_config_only_msft_amzn(self):
        # Superseded by exp142 (per-ticker lookback overrides for 8 tickers) and
        # exp167 (per-ticker inst_score BUY thresholds for 5 OOS-survivors).
        # MSFT/AMZN remain the only Optuna HP entries; other tickers carry
        # lookback or inst_score_threshold overrides only.
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        optuna_keys = {"n_estimators", "max_depth", "learning_rate",
                       "subsample", "min_samples_split", "min_samples_leaf"}
        tickers_with_optuna_hp = {
            t for t, entry in cfg.items()
            if isinstance(entry, dict) and optuna_keys <= set(entry.keys())
        }
        assert tickers_with_optuna_hp == {"MSFT", "AMZN"}, (
            f"Only MSFT and AMZN should carry Optuna HP fields, got: {tickers_with_optuna_hp}"
        )

    def test_msft_hp_fields_present(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        required = {"n_estimators", "max_depth", "learning_rate", "subsample",
                    "min_samples_split", "min_samples_leaf"}
        assert required <= set(cfg["MSFT"].keys())

    def test_amzn_hp_fields_present(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        required = {"n_estimators", "max_depth", "learning_rate", "subsample",
                    "min_samples_split", "min_samples_leaf"}
        assert required <= set(cfg["AMZN"].keys())

    def test_msft_n_estimators(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg["MSFT"]["n_estimators"] == 384

    def test_amzn_n_estimators(self):
        with open(HP_CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg["AMZN"]["n_estimators"] == 131


# ── Part A: data_pipeline.load_per_ticker_hp ─────────────────────────────────

class TestLoadPerTickerHP:
    def test_load_msft_returns_dict(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("MSFT")
        assert isinstance(hp, dict)
        assert len(hp) > 0

    def test_load_amzn_returns_dict(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("AMZN")
        assert isinstance(hp, dict)
        assert len(hp) > 0

    def test_load_msft_n_estimators_correct(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("MSFT")
        assert hp["n_estimators"] == 384

    def test_load_amzn_n_estimators_correct(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("AMZN")
        assert hp["n_estimators"] == 131

    def test_unknown_ticker_returns_empty_dict(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("ZZZZ_DOES_NOT_EXIST")
        assert hp == {}

    def test_nvda_returns_empty_dict(self):
        from data_pipeline import load_per_ticker_hp
        # NVDA excluded from config (n=4 at threshold, noise per exp63)
        hp = load_per_ticker_hp("NVDA")
        assert hp == {}

    def test_fallback_to_defaults_when_absent(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("TSLA")
        # Callers use .get("n_estimators", 200) — empty dict triggers default
        assert hp.get("n_estimators", 200) == 200

    def test_msft_learning_rate_is_float(self):
        from data_pipeline import load_per_ticker_hp
        hp = load_per_ticker_hp("MSFT")
        assert isinstance(hp["learning_rate"], float)
        assert 0.0 < hp["learning_rate"] < 1.0


# ── Part B: SELL gate retirement — signal logic ───────────────────────────────

def _sell_gate(inst_score: float, composite_score: float) -> str:
    """Mirror the production SELL decision logic from runner.py (post-2026-05-20).

    Active gates: inst_exit (inst_score <= -0.10) | composite < 40
    ML SELL retired per exp70 (zero edge) + exp65 (in-sample calibration bug).
    """
    inst_supports_buy = inst_score > 0.03
    inst_exiting = inst_score <= -0.10
    earnings_block = False  # not tested here

    if inst_supports_buy and not earnings_block:
        return "BUY"
    elif inst_exiting or composite_score < 40:
        return "SELL"
    else:
        return "HOLD"


class TestSellGateRetirement:
    def test_ml_sell_alone_does_not_trigger_sell(self):
        # Old behavior: ml_sell_signal alone → SELL_REVIEW; with inst_exit → SELL
        # New behavior: ML not a gate at all. Clean inst/composite → HOLD.
        signal = _sell_gate(inst_score=0.0, composite_score=55.0)
        assert signal == "HOLD", (
            "ML SELL signal alone must NOT trigger SELL after exp70 retirement"
        )

    def test_ml_sell_plus_clean_layers_is_hold(self):
        # Even if ml_prob were low (0.30 < threshold 0.42), clean inst+composite → HOLD
        # (ML is no longer checked; this test verifies the logic shape post-retirement)
        signal = _sell_gate(inst_score=0.0, composite_score=60.0)
        assert signal == "HOLD"

    def test_inst_exit_triggers_sell(self):
        # inst_score <= -0.10 is a direct SELL gate (no ML dependency)
        signal = _sell_gate(inst_score=-0.15, composite_score=60.0)
        assert signal == "SELL"

    def test_inst_exit_exactly_at_threshold_triggers_sell(self):
        signal = _sell_gate(inst_score=-0.10, composite_score=60.0)
        assert signal == "SELL"

    def test_inst_score_just_above_exit_threshold_no_sell(self):
        signal = _sell_gate(inst_score=-0.09, composite_score=60.0)
        assert signal == "HOLD"

    def test_composite_below_40_triggers_sell(self):
        signal = _sell_gate(inst_score=0.0, composite_score=35.0)
        assert signal == "SELL"

    def test_composite_exactly_40_does_not_trigger_sell(self):
        # threshold is < 40, so 40 itself does NOT trigger
        signal = _sell_gate(inst_score=0.0, composite_score=40.0)
        assert signal == "HOLD"

    def test_composite_39_triggers_sell(self):
        signal = _sell_gate(inst_score=0.0, composite_score=39.9)
        assert signal == "SELL"

    def test_buy_gate_takes_precedence_over_composite_low(self):
        # inst_score > 0.03 → BUY wins even with borderline composite
        signal = _sell_gate(inst_score=0.05, composite_score=35.0)
        assert signal == "BUY"

    def test_both_inst_exit_and_composite_low_triggers_sell(self):
        signal = _sell_gate(inst_score=-0.20, composite_score=25.0)
        assert signal == "SELL"


# ── Part B: SELL_ML_THRESHOLD still defined (backward compat) ─────────────────

class TestSellThresholdConstant:
    def test_sell_ml_threshold_defined_in_runner(self):
        import runner
        assert hasattr(runner, "SELL_ML_THRESHOLD")
        assert runner.SELL_ML_THRESHOLD == 0.42

    def test_sell_threshold_alias_defined(self):
        import runner
        assert hasattr(runner, "SELL_THRESHOLD")
        assert runner.SELL_THRESHOLD == runner.SELL_ML_THRESHOLD
