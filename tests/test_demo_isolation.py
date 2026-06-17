"""Verify that demo_data.py leaks no real data from universe.yaml."""
from pathlib import Path
import json
import sys

import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import demo_data  # noqa: E402


def _real_universe():
    with open(ROOT / "universe.yaml") as f:
        return yaml.safe_load(f)


# ── account key / label isolation ─────────────────────────────────────────────

def test_demo_account_keys_have_demo_prefix():
    """All account keys in demo universe must start with DEMO_."""
    accounts = demo_data.load_universe().get("accounts", {})
    assert accounts
    for key in accounts:
        assert key.startswith("DEMO_"), f"Account key {key!r} missing DEMO_ prefix"


def test_demo_accounts_exclude_real_keys():
    """Demo account keys must not match any real account key."""
    real_keys = set(_real_universe().get("accounts", {}).keys())
    demo_keys = set(demo_data.load_universe().get("accounts", {}).keys())
    overlap = demo_keys & real_keys
    assert not overlap, f"Demo accounts overlap with real: {overlap}"


def test_demo_account_labels_have_demo_prefix():
    """Every visible account label in demo must start with DEMO_."""
    for key, acct in demo_data.load_universe().get("accounts", {}).items():
        label = acct.get("label", key)
        assert label.startswith("DEMO_"), (
            f"Account {key!r} label {label!r} does not start with DEMO_"
        )


def test_real_account_labels_not_in_demo():
    """Real account labels from universe.yaml must not appear in demo universe."""
    real_labels = {
        v.get("label", k)
        for k, v in _real_universe().get("accounts", {}).items()
    }
    demo_labels = {
        v.get("label", k)
        for k, v in demo_data.load_universe().get("accounts", {}).items()
    }
    leaked = real_labels & demo_labels
    assert not leaked, f"Real account labels leaked into demo: {leaked}"


# ── schwab hash isolation ─────────────────────────────────────────────────────

def test_demo_schwab_account_map_is_empty():
    """Demo universe must not expose real Schwab account hashes."""
    acct_map = demo_data.load_universe().get("schwab_account_map", {})
    assert acct_map == {}, f"Demo schwab_account_map is not empty: {acct_map}"


def test_real_hashes_not_in_demo():
    """No real Schwab hash should appear anywhere in demo_data output."""
    real_hashes = set(
        v for v in _real_universe().get("schwab_account_map", {}).values() if v
    )
    if not real_hashes:
        pytest.skip("no real hashes in universe.yaml")
    demo_str = json.dumps(demo_data.load_universe())
    for h in real_hashes:
        assert h not in demo_str, f"Real Schwab hash leaked into demo: {h[:8]}..."


# ── cost-basis isolation ──────────────────────────────────────────────────────

def test_real_cost_basis_keys_not_in_demo():
    """Demo cost_basis keys must not overlap with real cost_basis keys."""
    real_cb = set(_real_universe().get("cost_basis", {}).keys())
    demo_cb = set(demo_data.load_universe().get("cost_basis", {}).keys())
    overlap = demo_cb & real_cb
    assert not overlap, f"Demo cost_basis overlaps real: {overlap}"


def test_real_share_counts_not_in_demo():
    """For any ticker in BOTH cost_bases, share counts must differ."""
    real_cb = _real_universe().get("cost_basis", {})
    demo_cb = demo_data.load_universe().get("cost_basis", {})
    for ticker in real_cb:
        if ticker in demo_cb:
            r = real_cb[ticker].get("shares")
            d = demo_cb[ticker].get("shares")
            if r is not None and d is not None:
                assert r != d, f"{ticker}: same share count {r} in real and demo"


# ── signal isolation ──────────────────────────────────────────────────────────

def test_demo_signals_use_demo_accounts():
    """Signals in demo mode must reference only DEMO_ accounts."""
    signals = demo_data.load_latest_signals().get("signals", [])
    assert signals
    for sig in signals:
        acct = sig.get("account", "")
        assert acct.startswith("DEMO_"), (
            f"{sig['ticker']} signal references non-DEMO account: {acct!r}"
        )


def test_demo_signals_account_keys_exist_in_demo_universe():
    """All demo signal account keys must exist in demo universe accounts dict."""
    demo_accts = set(demo_data.load_universe().get("accounts", {}).keys())
    for sig in demo_data.load_latest_signals().get("signals", []):
        acct = sig.get("account", "")
        assert acct in demo_accts, (
            f"{sig['ticker']} signal account {acct!r} not in demo universe"
        )


def test_demo_has_buy_and_sell_signals():
    """Demo should have at least one BUY and one SELL for visual variety."""
    signals = demo_data.load_latest_signals().get("signals", [])
    kinds = {s.get("signal") for s in signals}
    assert "BUY" in kinds, "No BUY signals in demo"
    assert "SELL" in kinds, "No SELL signals in demo"


# ── non-standard ticker isolation ─────────────────────────────────────────────

def test_real_nonstandard_tickers_not_in_demo():
    """CVRs and obscure tickers from a private portfolio must not leak into demo data."""
    non_standard = {"000CVR000", "111CVR111", "PLACEHOLDER1", "PLACEHOLDER2"}
    demo_str = json.dumps(demo_data.load_universe())
    for ticker in non_standard:
        assert ticker not in demo_str, (
            f"Non-standard ticker {ticker!r} found in demo data"
        )
