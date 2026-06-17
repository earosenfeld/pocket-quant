"""Tests for feature_enrichment.py (exp40 signal-layer ML features)."""
import numpy as np
import pandas as pd
import pytest

from feature_enrichment import (
    SIGNAL_FEATURE_COLUMNS,
    enrich_features,
    get_signal_feature_columns,
)


@pytest.fixture
def base_df():
    """A minimal technical feature matrix indexed by trading dates."""
    idx = pd.date_range("2023-01-02", periods=20, freq="B")
    return pd.DataFrame(
        {"Close": np.linspace(100, 120, 20), "RSI_14": np.linspace(40, 60, 20)},
        index=idx,
    )


def test_flag_false_returns_frame_unchanged(base_df):
    """enable_signal_features=False must not add signal columns."""
    out = enrich_features(base_df, "AAPL", enable_signal_features=False)
    for col in SIGNAL_FEATURE_COLUMNS:
        assert col not in out.columns
    assert list(out.columns) == list(base_df.columns)


def test_flag_true_adds_all_signal_columns(base_df):
    """enable_signal_features=True must append all four signal columns."""
    out = enrich_features(base_df, "AAPL", enable_signal_features=True)
    for col in SIGNAL_FEATURE_COLUMNS:
        assert col in out.columns
    assert len(out) == len(base_df)


def test_inst_lookup_asof_merge(base_df):
    """inst_score is backward-filled: rows before the first entry are neutral."""
    # entry visible from 2023-01-10 onward
    inst_lookup = {("AAPL", "2023-01-10"): 0.5}
    out = enrich_features(
        base_df, "AAPL", enable_signal_features=True, inst_lookup=inst_lookup
    )
    before = out.loc[out.index < "2023-01-10", "sig_inst_score"]
    after = out.loc[out.index >= "2023-01-10", "sig_inst_score"]
    assert (before == 0.0).all()
    assert (after == 0.5).all()


def test_pipe_string_lookup_keys(base_df):
    """Lookup keys in 'TICKER|DATE' form (exp12 cache style) are accepted."""
    out = enrich_features(
        base_df, "AAPL", enable_signal_features=True,
        inst_lookup={"AAPL|2023-01-02": 0.3},
    )
    assert (out["sig_inst_score"] == 0.3).all()


def test_lookup_ignores_other_tickers(base_df):
    """Only the requested ticker's lookup entries are merged."""
    out = enrich_features(
        base_df, "AAPL", enable_signal_features=True,
        inst_lookup={("MSFT", "2023-01-02"): 0.9},
    )
    assert (out["sig_inst_score"] == 0.0).all()


def test_scalar_features_broadcast(base_df):
    """earnings_dir / sector_mom_rank scalars broadcast across all rows."""
    out = enrich_features(
        base_df, "AAPL", enable_signal_features=True,
        earnings_dir=1.0, sector_mom_rank=3.0,
    )
    assert (out["sig_earnings_dir"] == 1.0).all()
    assert (out["sig_sector_mom_rank"] == 3.0).all()


def test_missing_data_fills_neutral(base_df):
    """No lookups / no scalars => all signal columns are neutral 0.0."""
    out = enrich_features(base_df, "AAPL", enable_signal_features=True)
    for col in SIGNAL_FEATURE_COLUMNS:
        assert (out[col] == 0.0).all()


def test_get_signal_feature_columns_is_stable_copy():
    cols = get_signal_feature_columns()
    assert cols == SIGNAL_FEATURE_COLUMNS
    cols.append("mutated")
    assert "mutated" not in SIGNAL_FEATURE_COLUMNS  # returned a copy


def test_build_feature_matrix_flag_off_excludes_columns():
    """data_pipeline.build_feature_matrix default must not enrich (production safe)."""
    import inspect
    from data_pipeline import build_feature_matrix
    sig = inspect.signature(build_feature_matrix)
    assert sig.parameters["enable_signal_features"].default is False
    assert sig.parameters["enrichment_lookups"].default is None
