"""Ticker validity helpers.

Schwab holdings can include non-tradeable identifiers (CUSIPs, CVRs from M&A
deals, expired warrants) that yfinance can't resolve. Filter these out before
hitting yfinance to silence "possibly delisted; no timezone found" spam.
"""
from __future__ import annotations

import re

# Canonical equity ticker: 1-5 uppercase letters, optional class suffix like
# .A / -B / .PR / .WS. Includes ETFs and ADRs. Excludes anything with embedded
# digits in the leading segment (CUSIPs/CVRs typically start with 3 digits).
_TICKER_RE = re.compile(r"^[A-Z]{1,5}([.\-][A-Z0-9]{1,3})?$")

# Index/futures symbols yfinance accepts (^VIX, ^GSPC, ES=F, etc.)
_INDEX_RE = re.compile(r"^[\^][A-Z0-9]{1,8}$|^[A-Z]{1,4}=[A-Z]$")


def is_tradeable_symbol(symbol: str | None) -> bool:
    """Return True if `symbol` looks like something yfinance can resolve.

    False for CUSIPs, CVR identifiers, empty strings. Used to skip yfinance
    calls on Schwab holdings like 000CVR000 / 111CVR111 (Contingent Value
    Rights, leftover from M&A deals) that have no market data.
    """
    if not symbol or not isinstance(symbol, str):
        return False
    s = symbol.strip().upper()
    if not s:
        return False
    return bool(_TICKER_RE.match(s) or _INDEX_RE.match(s))
