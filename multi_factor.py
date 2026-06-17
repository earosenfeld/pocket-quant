"""Multi-factor scoring for live recommendations.

IMPORTANT: All scores in this module reflect CURRENT-STATE data (yfinance.info,
analyst consensus, etc.). They are correct for live decision-making (today's
recommendation uses today's data) but MUST NOT be replayed in historical
backtests -- doing so would leak future fundamentals into past decisions.

Historical backtesting paths (strategy_backtest.py) intentionally avoid this
module and use a price-only `_trailing_composite_proxy` instead. See
output/pit_quality_audit.md for the full audit and rationale.

Factor framework (each 0-100):

  SMART MONEY (50% weight) -- what informed players are doing:
      * 13F institutional flow (60% of pillar) -- Buffett, Dalio, Burry, etc.
        Weighted by validated edge (institutional_backtest.py)
      * Congressional trades (25% of pillar) -- STOCK Act disclosures
        Aggregated net dollar flow per ticker
      * Analyst consensus (15% of pillar) -- yfinance recommendations
  QUALITY     (25% weight): ROE > 15%, low debt-to-equity, stable margins
  MOMENTUM    (15% weight): above 200MA, sector momentum, RSI sweet spot
  VALUE       (10% weight): forward P/E, PEG < 1.5, EV/EBITDA, P/B
  EARNINGS    ( 0% weight): PIT panel (exp22b) found IC collapsed to 0.004
                             -- weight zeroed 2026-05-13.

Total = 100%. Weights promoted from exp22b PIT panel (commit 166afc9):
IC_4w improved 0.072 -> 0.097 (delta +0.025, p=0.001) vs baseline 30/20/20/15/15.
Smart Money is the dominant factor; Earnings zeroed as point-in-time IC is near zero.

Final score 0-100. Anything above 65 = HIGH CONVICTION.

Free data via yfinance.Ticker.info -- slower per-ticker but doable for
a screened candidate list (not whole 250-ticker universe at once).
"""

import json
import logging
import sys
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).parent / "output"


@dataclass
class FactorScores:
    ticker: str
    quality: float        # 0-100
    value: float          # 0-100
    momentum: float       # 0-100
    smart_money: float    # 0-100  (was: sentiment)
    earnings_quality: float  # 0-100
    composite: float      # weighted total
    conviction: str       # HIGH / MEDIUM / LOW
    details: dict = field(default_factory=dict)
    # Keep `sentiment` for backwards compatibility with existing JSON cache readers
    sentiment: float = 0.0


def _normalize(value: float, low: float, high: float, invert: bool = False) -> float:
    """Map value into 0-100 range. invert=True means lower is better."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 50.0
    if high == low:
        return 50.0
    pct = (value - low) / (high - low) * 100
    pct = max(0, min(100, pct))
    return 100 - pct if invert else pct


def _score_quality(info: dict) -> tuple[float, dict]:
    """ROE, debt/equity, profit margins, current ratio."""
    roe = info.get("returnOnEquity", None)
    de = info.get("debtToEquity", None)
    margin = info.get("profitMargins", None)
    current_ratio = info.get("currentRatio", None)

    roe_score = _normalize(roe * 100 if roe else None, 0, 30)        # 30%+ ROE = top
    de_score = _normalize(de, 0, 200, invert=True)                    # low debt = good
    margin_score = _normalize(margin * 100 if margin else None, 0, 25)
    cr_score = _normalize(current_ratio, 0.5, 3)

    composite = (roe_score * 0.40 + de_score * 0.25 +
                 margin_score * 0.25 + cr_score * 0.10)
    return composite, {
        "ROE":             f"{roe*100:.1f}%" if roe else "—",
        "Debt/Equity":     f"{de:.0f}" if de else "—",
        "Profit margin":   f"{margin*100:.1f}%" if margin else "—",
        "Current ratio":   f"{current_ratio:.2f}" if current_ratio else "—",
    }


def _score_value(info: dict) -> tuple[float, dict]:
    """Forward P/E, PEG, EV/EBITDA, P/B."""
    fwd_pe = info.get("forwardPE", None)
    peg = info.get("pegRatio", None) or info.get("trailingPegRatio", None)
    ev_ebitda = info.get("enterpriseToEbitda", None)
    pb = info.get("priceToBook", None)

    pe_score = _normalize(fwd_pe, 5, 60, invert=True)        # <15 = great, >40 = bad
    peg_score = _normalize(peg, 0, 4, invert=True)            # <1 = great
    ev_score = _normalize(ev_ebitda, 5, 40, invert=True)
    pb_score = _normalize(pb, 0.5, 15, invert=True)

    composite = (pe_score * 0.35 + peg_score * 0.30 +
                 ev_score * 0.20 + pb_score * 0.15)
    return composite, {
        "Fwd P/E":      f"{fwd_pe:.1f}" if fwd_pe else "—",
        "PEG":          f"{peg:.2f}" if peg else "—",
        "EV/EBITDA":    f"{ev_ebitda:.1f}" if ev_ebitda else "—",
        "P/B":          f"{pb:.2f}" if pb else "—",
    }


def _score_momentum(close: pd.Series, sector_score: float = 0.0) -> tuple[float, dict]:
    """Above 200MA, 21d/63d returns, RSI not extreme."""
    if len(close) < 50:
        return 50.0, {"data": "insufficient"}
    current = float(close.iloc[-1])
    ma200 = float(close.iloc[-min(200, len(close)):].mean())
    pct_above = (current - ma200) / ma200 * 100

    # 21d return
    if len(close) >= 22:
        ret_21 = (current - float(close.iloc[-22])) / float(close.iloc[-22]) * 100
    else:
        ret_21 = 0
    # 63d return
    if len(close) >= 64:
        ret_63 = (current - float(close.iloc[-64])) / float(close.iloc[-64]) * 100
    else:
        ret_63 = 0

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    rsi = float((100 - 100 / (1 + rs)).iloc[-1]) if len(gain.dropna()) > 0 else 50

    # Score components
    ma_score = _normalize(pct_above, -10, 30)            # +30% above MA = top
    r21_score = _normalize(ret_21, -10, 15)
    r63_score = _normalize(ret_63, -15, 30)
    # RSI sweet spot is 40-60. Penalize both extremes.
    rsi_score = 100 - abs(rsi - 50) * 1.5
    rsi_score = max(0, min(100, rsi_score))

    sector_norm = _normalize(sector_score, -8, 8)        # sector momentum vs SPY

    composite = (ma_score * 0.30 + r21_score * 0.20 + r63_score * 0.20 +
                 rsi_score * 0.15 + sector_norm * 0.15)
    return composite, {
        "Above 200MA":  f"{pct_above:+.1f}%",
        "21d return":   f"{ret_21:+.1f}%",
        "63d return":   f"{ret_63:+.1f}%",
        "RSI":          f"{rsi:.0f}",
        "Sector momo":  f"{sector_score:+.1f}",
    }


def _score_smart_money(ticker: str, info: dict, inst_sentiment_dict: dict,
                       political_sentiment_dict: dict) -> tuple[float, dict]:
    """
    Smart Money pillar — what informed players are doing.
    Combines 13F institutional flow + congressional trades + analyst consensus.

    Weights within pillar:
      13F institutional:   60% (validated +11pp/+4pp edges for Buffett/Dalio)
      Congressional:        25% (insider knowledge proxy)
      Analyst consensus:    15% (lagging but useful as confirmation)
    """
    # 1. Institutional 13F (60% of pillar)
    inst_data = inst_sentiment_dict.get(ticker, {})
    inst_score = inst_data.get("score", 0.0)
    inst_norm = _normalize(inst_score, -0.3, 0.3)

    # 2. Congressional (25% of pillar)
    pol_data = political_sentiment_dict.get(ticker, {})
    pol_score = pol_data.get("score", 0.0)
    pol_net = pol_data.get("net_dollars", 0)
    pol_norm = _normalize(pol_score, -1.0, 1.0)
    if not pol_data:
        # No congressional activity = neutral, not penalty
        pol_norm = 50

    # 3. Analyst consensus (15% of pillar)
    rec = info.get("recommendationMean", None)
    n_analysts = info.get("numberOfAnalystOpinions", 0) or 0
    if rec and n_analysts >= 3:
        analyst_norm = _normalize(rec, 1, 5, invert=True)
    else:
        analyst_norm = 50

    composite = inst_norm * 0.60 + pol_norm * 0.25 + analyst_norm * 0.15

    return composite, {
        "Inst sentiment":    f"{inst_score:+.2f}",
        "Inst buyers":       ", ".join(inst_data.get("buying", [])[:2]) if inst_data.get("buying") else "—",
        "Inst sellers":      ", ".join(inst_data.get("selling", [])[:2]) if inst_data.get("selling") else "—",
        "Congressional $":   f"${pol_net:+,.0f}" if pol_data else "—",
        "Cong. buyers":      pol_data.get("n_buys", 0) if pol_data else 0,
        "Cong. sellers":     pol_data.get("n_sells", 0) if pol_data else 0,
        "Analyst rating":    f"{rec:.2f}" if rec else "—",
        "# analysts":        n_analysts,
    }


def _score_earnings_quality(info: dict, ticker_earnings_data: dict) -> tuple[float, dict]:
    """Revenue growth + earnings reliability + no imminent earnings noise."""
    rev_growth = info.get("revenueGrowth", None)
    earn_growth = info.get("earningsGrowth", None)

    rev_score = _normalize(rev_growth * 100 if rev_growth else None, -5, 25)
    earn_score = _normalize(earn_growth * 100 if earn_growth else None, -10, 40)

    # Penalty if earnings within 7 days (signal will be noisy)
    earnings_penalty = 0
    days_until = ticker_earnings_data.get("days_until")
    if days_until is not None and 0 <= days_until <= 7:
        earnings_penalty = 30   # subtract from final score

    composite = rev_score * 0.50 + earn_score * 0.50 - earnings_penalty
    composite = max(0, min(100, composite))
    return composite, {
        "Rev growth":      f"{rev_growth*100:.1f}%" if rev_growth else "—",
        "Earn growth":     f"{earn_growth*100:.1f}%" if earn_growth else "—",
        "Days to earnings": days_until if days_until is not None else "—",
        "Earnings penalty": earnings_penalty,
    }


def score_ticker(ticker: str,
                 inst_sentiment_dict: dict | None = None,
                 sector_momentum_dict: dict | None = None,
                 earnings_dict: dict | None = None,
                 political_sentiment_dict: dict | None = None) -> Optional[FactorScores]:
    """Return composite multi-factor score for one ticker."""
    import yfinance as yf
    from data_pipeline import fetch_ohlcv

    inst_sentiment_dict = inst_sentiment_dict or {}
    sector_momentum_dict = sector_momentum_dict or {}
    earnings_dict = earnings_dict or {}
    political_sentiment_dict = political_sentiment_dict or {}

    try:
        # Fundamentals via yfinance.info
        t = yf.Ticker(ticker)
        info = t.info
        if not info or "regularMarketPrice" not in info:
            return None

        # Price data for momentum
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=320)).strftime("%Y-%m-%d")
        df = fetch_ohlcv(ticker, start, end)
        if df is None or df.empty:
            return None
        close = df["Close"].squeeze()

        # Sector momentum lookup (rough — map ticker to sector via info)
        sector = info.get("sector", "Unknown")
        # Simple sector ETF mapping
        sector_etf_map = {
            "Technology": "XLK", "Financial Services": "XLF",
            "Healthcare": "XLV", "Energy": "XLE",
            "Industrials": "XLI", "Consumer Defensive": "XLP",
            "Consumer Cyclical": "XLY", "Utilities": "XLU",
            "Basic Materials": "XLB", "Communication Services": "XLC",
            "Real Estate": "XLRE",
        }
        sector_etf = sector_etf_map.get(sector, "")
        sector_score = 0.0
        if sector_etf and sector_etf in sector_momentum_dict:
            sector_score = sector_momentum_dict[sector_etf].get("score", 0)

        # Score each factor
        quality, q_det = _score_quality(info)
        value, v_det = _score_value(info)
        momentum, m_det = _score_momentum(close, sector_score)
        smart_money, sm_det = _score_smart_money(ticker, info, inst_sentiment_dict,
                                                  political_sentiment_dict)
        earnings_data = earnings_dict.get(ticker, {})
        earnings_quality, e_det = _score_earnings_quality(info, earnings_data)

        # C9 weights (exp22b, commit 166afc9): IC_4w 0.072→0.097, p=0.001.
        # Earnings zeroed — PIT panel showed IC collapsed to 0.004.
        composite = (smart_money * 0.50 + quality * 0.25 + momentum * 0.15 +
                     value * 0.10 + earnings_quality * 0.00)
        composite = round(composite, 1)

        if composite >= 65:
            conviction = "HIGH"
        elif composite >= 55:
            conviction = "MEDIUM"
        else:
            conviction = "LOW"

        return FactorScores(
            ticker=ticker,
            quality=round(quality, 1),
            value=round(value, 1),
            momentum=round(momentum, 1),
            smart_money=round(smart_money, 1),
            sentiment=round(smart_money, 1),  # backwards-compat alias
            earnings_quality=round(earnings_quality, 1),
            composite=composite,
            conviction=conviction,
            details={
                "sector": sector,
                "quality": q_det,
                "value": v_det,
                "momentum": m_det,
                "smart_money": sm_det,
                "earnings": e_det,
            },
        )
    except Exception as e:
        logger.debug("scoring failed for %s: %s", ticker, e)
        return None


def screen_multi_factor(tickers: list[str],
                        min_composite: float = 55) -> list[FactorScores]:
    """Score a list of tickers and return those passing min_composite."""
    # Load shared data once
    inst = {}
    inst_path = OUTPUT_DIR / "institutional_cache.json"
    if inst_path.exists():
        try:
            inst = json.load(open(inst_path)).get("ticker_sentiment", {})
        except Exception:
            pass

    political = {}
    pol_path = OUTPUT_DIR / "political_ticker_sentiment.json"
    if pol_path.exists():
        try:
            political = json.load(open(pol_path))
        except Exception:
            pass

    sectors = {}
    sec_path = OUTPUT_DIR / "sector_momentum.json"
    if sec_path.exists():
        try:
            sec_data = json.load(open(sec_path))
            for s in sec_data.get("sectors", []):
                sectors[s["ticker"]] = s
        except Exception:
            pass

    earnings = {}
    earn_path = OUTPUT_DIR / "earnings_calendar.json"
    if earn_path.exists():
        try:
            earnings = json.load(open(earn_path))
            today = datetime.today().date()
            for t, info in earnings.items():
                try:
                    nd = datetime.strptime(info["next_date"], "%Y-%m-%d").date()
                    info["days_until"] = (nd - today).days
                except Exception:
                    pass
        except Exception:
            pass

    results = []
    for ticker in tickers:
        scored = score_ticker(ticker, inst, sectors, earnings, political)
        if scored and scored.composite >= min_composite:
            results.append(scored)

    results.sort(key=lambda s: -s.composite)
    return results


def cache_multi_factor(tickers: list[str], min_composite: float = 55) -> dict:
    """Run screen + cache results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scored = screen_multi_factor(tickers, min_composite)
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "scores": [asdict(s) for s in scored],
        "n_screened": len(tickers),
        "n_passing": len(scored),
        "min_composite": min_composite,
    }
    with open(OUTPUT_DIR / "multi_factor_scores.json", "w") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Use the broad universe from discovery.py
    from discovery import BROAD_UNIVERSE
    print(f"Multi-factor screening {len(BROAD_UNIVERSE)} tickers...")
    print("This is slower than RSI screening — fundamentals require per-ticker yfinance.info")
    print()

    payload = cache_multi_factor(list(BROAD_UNIVERSE), min_composite=55)
    scored = payload["scores"]

    print()
    print("=" * 95)
    print(f"MULTI-FACTOR RESULTS: {len(scored)} of {payload['n_screened']} passing (composite >= 55)")
    print("=" * 95)
    print(f"{'Rank':<5}{'Ticker':<8}{'Composite':<11}{'SmartM':<8}{'Qual':<7}{'Mom':<7}{'Val':<7}{'Earn':<7}{'Conviction'}")
    for i, s in enumerate(scored[:25], start=1):
        sm = s.get("smart_money", s.get("sentiment", 0))
        print(f"{i:<5}{s['ticker']:<8}{s['composite']:<11.1f}"
              f"{sm:<8.1f}{s['quality']:<7.1f}{s['momentum']:<7.1f}"
              f"{s['value']:<7.1f}{s['earnings_quality']:<7.1f}{s['conviction']}")
