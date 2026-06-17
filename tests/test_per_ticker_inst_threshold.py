"""Tests for per-ticker inst_score_threshold overrides (exp167 OOS survivors)."""

from data_pipeline import load_per_ticker_inst_threshold, load_per_ticker_hp


def test_AMZN_threshold_006():
    assert load_per_ticker_inst_threshold("AMZN") == 0.06


def test_MSFT_threshold_005():
    assert load_per_ticker_inst_threshold("MSFT") == 0.05


def test_MMM_threshold_005():
    assert load_per_ticker_inst_threshold("MMM") == 0.05


def test_JNJ_threshold_001():
    assert load_per_ticker_inst_threshold("JNJ") == 0.01


def test_SHOP_threshold_001():
    assert load_per_ticker_inst_threshold("SHOP") == 0.01


def test_no_override_returns_default():
    # Tickers without overrides fall back to global 0.03 (exp8/exp11 winner)
    assert load_per_ticker_inst_threshold("NVDA") == 0.03
    assert load_per_ticker_inst_threshold("AAPL") == 0.03
    assert load_per_ticker_inst_threshold("GOOGL") == 0.03


def test_custom_default_returned():
    assert load_per_ticker_inst_threshold("NVDA", default=0.10) == 0.10


def test_optuna_hp_preserved_alongside_threshold():
    # MSFT/AMZN keep their Optuna hyperparams; threshold is additive
    msft = load_per_ticker_hp("MSFT")
    assert msft.get("n_estimators") == 384
    assert msft.get("inst_score_threshold") == 0.05
    amzn = load_per_ticker_hp("AMZN")
    assert amzn.get("n_estimators") == 131
    assert amzn.get("inst_score_threshold") == 0.06


def test_killed_overrides_absent():
    # exp167 W6-winners that failed OOS must NOT have a threshold override
    for ticker in ["AMD", "BA", "CAT", "META", "NVDA", "PG", "PLTR"]:
        hp = load_per_ticker_hp(ticker)
        assert "inst_score_threshold" not in hp, (
            f"{ticker} should have no inst_score_threshold (exp167 OOS-killed)"
        )
