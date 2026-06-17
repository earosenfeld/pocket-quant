"""Tests for per-ticker lookback_years overrides (exp142 OOS survivors)."""

from data_pipeline import load_per_ticker_lookback, load_per_ticker_hp


def test_T_override_25yr():
    assert load_per_ticker_lookback("T", default=20) == 25


def test_JPM_override_12yr():
    assert load_per_ticker_lookback("JPM", default=20) == 12


def test_INTC_override_12yr():
    assert load_per_ticker_lookback("INTC", default=20) == 12


def test_WMT_override_30yr():
    assert load_per_ticker_lookback("WMT", default=20) == 30


def test_BA_override_30yr():
    assert load_per_ticker_lookback("BA", default=20) == 30


def test_CAT_override_30yr():
    assert load_per_ticker_lookback("CAT", default=20) == 30


def test_CSCO_override_30yr():
    assert load_per_ticker_lookback("CSCO", default=20) == 30


def test_PG_override_12yr():
    assert load_per_ticker_lookback("PG", default=20) == 12


def test_no_override_returns_default():
    # NVDA / AAPL / GOOGL etc. have no lookback override → default
    assert load_per_ticker_lookback("NVDA", default=20) == 20
    assert load_per_ticker_lookback("AAPL", default=20) == 20


def test_rejected_overrides_absent():
    # exp142 killed these 5 as W6-overfit noise — must NOT be in config
    for ticker in ["KO", "IBM", "BAC", "MMM", "MCD"]:
        hp = load_per_ticker_hp(ticker)
        assert "lookback_years" not in hp, f"{ticker} should have no lookback override (exp142 killed)"


def test_optuna_hp_preserved():
    # MSFT/AMZN Optuna hyperparams from exp63 must remain
    msft = load_per_ticker_hp("MSFT")
    assert msft.get("n_estimators") == 384
    amzn = load_per_ticker_hp("AMZN")
    assert amzn.get("n_estimators") == 131
