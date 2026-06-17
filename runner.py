"""
Daily alert runner.

Two modes:
  --mode train   Full pipeline per ticker: fetch, features, train ensemble,
                 backtest, save model. Run weekly (e.g. Sunday night).
  --mode signal  Load cached models, fetch latest data, generate today's
                 signals. Fast (~10s per ticker). Run daily after close.

Usage:
  python runner.py --mode train
  python runner.py --mode signal
  python runner.py --mode signal --dry-run   (print payload, don't send)
"""

import argparse
import json
import logging
import os
import sys

# Windows console UTF-8 fix
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("runner")

MODELS_DIR = Path("models")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_LOOKBACK_YEARS = 20   # 2006→present: raised from 12 on 2026-05-20 per exp72 (+0.76pp W6 BUY@0.55). Adaptive per ticker — yfinance returns from IPO if start predates listing (META/TSLA/NVDA etc unaffected).
SIGNAL_LOOKBACK_DAYS = 400   # enough history for all indicators
SELL_ML_THRESHOLD = 0.42     # P(up) <= this — kept for display/informational use only.
# ML SELL retired 2026-05-20: exp70 measured zero edge (45.7% vs 45.7% baseline, p=0.51);
# exp65 identified in-sample isotonic calibration bug inflating historical SELL hit rate claims.
# The 54% SELL figure cited in signal_backtest.py measured RSI overbought crossovers (composite
# layer), NOT ML P(up) <= 0.42. SELL path now uses inst_exit + composite<40 gates only.
SELL_THRESHOLD = SELL_ML_THRESHOLD  # alias for backward compat with any future callers
RETRAIN_EVERY_DAYS = 7       # model cache TTL

# Position sizing by risk profile
RISK_SIZING = {
    "aggressive":   {"kelly_mult": 0.75, "max_pct": 0.40},
    "moderate":     {"kelly_mult": 0.50, "max_pct": 0.25},
    "conservative": {"kelly_mult": 0.25, "max_pct": 0.15},
}


@dataclass
class TickerSignal:
    ticker: str
    account: str
    account_label: str
    signal: str              # BUY / SELL / HOLD
    confidence_pct: float    # model P(up) 0-100
    current_price: float
    stop_loss: float
    take_profit: float
    rationale: str
    top_features: list[str]
    dollar_amount: float     # suggested position size in dollars
    shares: int              # suggested shares to buy/sell
    position_pct: float      # % of account capital
    ml_prob_5d: Optional[float] = None          # 5d-horizon P(up) 0-1 (informational, not a gate)
    ml_confidence_5d_pct: Optional[float] = None  # 5d-horizon confidence 0-100
    inst_score: float = 0.0                      # per-ticker institutional sentiment score (-1 to 1)
    composite_score: float = 50.0               # multi-factor composite score (0-100)
    trailing_stop_status: Optional[str] = None  # TRIGGERED / WATCH / SAFE from trailing_stops.json
    pead_score: Optional[float] = None          # post-earnings drift score (-1 to +1, informational)


@dataclass
class DailyPayload:
    date: str
    market_health: dict
    institutional_summary: str
    political_summary: str
    signals: list[TickerSignal]
    dca_reminder: Optional[str]
    bubble_warning: Optional[str]
    crash_warning: Optional[str]
    hysa_status: Optional[dict] = None
    sector_rotation_recommendations: Optional[dict] = None


def _model_path(ticker: str) -> Path:
    return MODELS_DIR / ticker.replace("^", "IDX_") / "ensemble"


def _model_is_fresh(ticker: str) -> bool:
    path = _model_path(ticker)
    meta = path / "metadata.json"
    if not meta.exists():
        return False
    age_days = (datetime.now() - datetime.fromtimestamp(meta.stat().st_mtime)).days
    return age_days < RETRAIN_EVERY_DAYS


def _train_ticker(ticker: str, start: str, end: str, epochs: int = 50) -> bool:
    """Full pipeline for one ticker — saves model to disk."""
    from data_pipeline import build_feature_matrix
    from clustering import fit_regime_clusters, append_cluster_features
    from ensemble import train_ensemble
    from persistence import save_ensemble

    try:
        logger.info("[TRAIN] %s", ticker)
        df = build_feature_matrix(ticker, start, end)

        cluster_result = fit_regime_clusters(df, n_clusters=5)
        df = append_cluster_features(df, cluster_result)

        ensemble_result = train_ensemble(
            df,
            models=["rf", "xgb", "dense"],
            epochs=epochs,
            test_fraction=0.2,
        )

        save_path = str(_model_path(ticker))
        save_ensemble(ensemble_result, path=save_path)
        logger.info("[TRAIN] %s — saved to %s", ticker, save_path)

        # Parallel 5d-horizon model (informational; does not gate BUY/SELL)
        try:
            from multi_horizon import train_5d_model
            train_5d_model(ticker, start, end)
        except Exception as _e5d:
            logger.warning("[TRAIN] %s — 5d model failed (non-fatal): %s", ticker, _e5d)

        return True

    except Exception as e:
        logger.error("[TRAIN] %s failed: %s", ticker, e)
        return False


def _position_size(prob: float, price: float, account_capital: float,
                   risk_profile: str) -> tuple[float, int, float]:
    """Return (dollar_amount, shares, position_pct) using Kelly-inspired sizing."""
    sizing = RISK_SIZING.get(risk_profile, RISK_SIZING["moderate"])
    # Edge = how far probability deviates from 0.5 (0→no edge, 0.5→max edge)
    edge = abs(prob - 0.5) * 2
    raw_pct = edge * sizing["kelly_mult"]
    position_pct = min(raw_pct, sizing["max_pct"])
    dollar_amount = round(account_capital * position_pct, 2)
    shares = int(dollar_amount / price) if price > 0 else 0
    return dollar_amount, shares, round(position_pct * 100, 1)


def _get_signal(ticker: str, account_key: str, account_label: str,
                account_capital: float = 10_000,
                risk_profile: str = "moderate",
                inst_sentiment: dict | None = None) -> Optional[TickerSignal]:
    """Load cached model, fetch latest data, return today's signal."""
    from data_pipeline import fetch_ohlcv, compute_features
    from clustering import fit_regime_clusters, append_cluster_features
    from ensemble import predict_ensemble
    from persistence import load_ensemble

    # ── Cooling period gate (Task 5 of discovery refactor) ────────────────────
    # Newly promoted tickers must pass 1 full signal cycle before they can
    # generate trade signals. Reads promotion_queue.json directly to avoid
    # creating an import dependency on discovery_engine.
    try:
        _qpath = Path(__file__).parent / "output" / "promotion_queue.json"
        if _qpath.exists():
            for _e in json.loads(_qpath.read_text()):
                if (_e.get("ticker") == ticker.upper() and
                    _e.get("applied") and not _e.get("cooling_passed")):
                    logger.info("[SIGNAL] %s in cooling period — returning HOLD", ticker)
                    return TickerSignal(
                        ticker=ticker, account=account_key, account_label=account_label,
                        signal="HOLD",
                        confidence_pct=50.0, current_price=0.0,
                        stop_loss=0.0, take_profit=0.0,
                        rationale="Cooling period — newly promoted; 1 signal cycle required",
                        top_features=[], dollar_amount=0.0, shares=0, position_pct=0.0,
                    )
    except Exception:
        pass    # never let cooling check break a signal pass

    try:
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=SIGNAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d")

        raw_df = fetch_ohlcv(ticker, start, end)
        if raw_df is None or raw_df.empty:
            logger.warning("[SIGNAL] %s — no data", ticker)
            return None

        df = compute_features(raw_df)
        if df.empty:
            return None

        cluster_result = fit_regime_clusters(df, n_clusters=5)
        df = append_cluster_features(df, cluster_result)

        model_path = str(_model_path(ticker))
        ensemble = load_ensemble(path=model_path)

        predictions = predict_ensemble(ensemble, df)
        today_prob = float(predictions[-1])

        current_price = float(df["Close"].iloc[-1])
        atr = float(df["ATR_14"].iloc[-1]) if "ATR_14" in df.columns else current_price * 0.02

        # Institutional sentiment nudge — big fish positions shift confidence ±6%
        inst_note = ""
        s_inst = None
        if inst_sentiment and ticker in inst_sentiment:
            s_inst = inst_sentiment[ticker]
            raw_score = s_inst.get("score", 0.0)
            nudge = raw_score * 0.06          # ±6% max
            today_prob = max(0.01, min(0.99, today_prob + nudge))

        # ─────────────────────────────────────────────────────────────────
        # ASSET-CLASS ROUTING — ETFs use allocation logic, stocks use signals
        # ─────────────────────────────────────────────────────────────────
        from asset_class_policy import is_etf

        _attr_inst_score = 0.0
        _attr_composite_score = 50.0

        if is_etf(ticker):
            # ETFs are allocation buckets, not stock picks.
            # Don't run them through the ML stock-prediction layer.
            # Their BUY/HOLD decision comes from deployment_plan.py / allocation_framework.py
            # based on target weights and current portfolio drift.
            # For runner.py we emit HOLD with informational note; the actual
            # buy/sell of ETFs happens through the deployment recommender.
            signal = "HOLD"
            inst_note = "ETF — allocation-driven, not signal-driven (see deployment plan)"
            today_prob = 0.50    # neutral — not used for ETFs

        else:
            # ─────────────────────────────────────────────────────────────
            # MULTI-GATE BUY DECISION (post-refactor 2026-05-07)
            # Per STRATEGY.md Section 5: "ML signals are an INPUT to evaluation,
            # never the decision."
            # ─────────────────────────────────────────────────────────────
            try:
                from multi_factor import score_ticker
                fs = score_ticker(ticker, inst_sentiment_dict=inst_sentiment or {})
                composite_score = float(fs.composite) if fs else 50.0
            except Exception as _mfe:
                logger.debug("multi_factor unavailable for %s: %s", ticker, _mfe)
                composite_score = 50.0    # neutral fallback if data missing
            _attr_composite_score = composite_score

            # Earnings proximity check (no BUY within 7 days of earnings)
            earnings_block = False
            try:
                from earnings import _get_next_earnings_date
                ed_str = _get_next_earnings_date(ticker)
                if ed_str:
                    ed = datetime.fromisoformat(ed_str).date()
                    days_to_earnings = (ed - datetime.today().date()).days
                    if 0 <= days_to_earnings <= 7:
                        earnings_block = True
            except Exception:
                pass

            # Decision gates
            # BUY path: inst_score > 0.03 is the primary gate (exp8/exp11 winner config, promoted 2026-05-13).
            # ML BUY at 47.7% hit rate was structural noise; removed from BUY trigger.
            # ML SELL retired 2026-05-20 per exp70 (zero edge) + exp65 (in-sample calibration bug).
            ml_sell_signal = today_prob <= SELL_ML_THRESHOLD  # informational/display only — not a gate
            inst_score = (s_inst or {}).get("score", 0.0)
            _attr_inst_score = inst_score
            # Per-ticker OOS-validated overrides (exp167, 2026-05-27):
            # AMZN=0.06, MSFT=0.05, MMM=0.05, JNJ=0.01, SHOP=0.01.
            # Fall back to global 0.03 (exp8/exp11 winner; was 0.10 pre-exp8).
            from data_pipeline import load_per_ticker_inst_threshold
            inst_threshold = load_per_ticker_inst_threshold(ticker, default=0.03)
            inst_supports_buy = inst_score > inst_threshold
            inst_exiting = inst_score <= -0.10

            # ── BUY: inst_score > 0.03 AND no earnings within 7d
            #        Composite score used as ranker (top positions preferred), not a hard gate
            if inst_supports_buy and not earnings_block:
                signal = "BUY"
            # ── SELL: inst exit OR composite < 40 — direct gates, no ML dependency.
            #         ML SELL gate retired 2026-05-20 per exp70 (zero edge measured) and
            #         exp65 (in-sample isotonic calibration bug inflated historical SELL claims).
            elif inst_exiting or composite_score < 40:
                signal = "SELL"
            else:
                signal = "HOLD"

        # Add institutional note, flagging institutions with NEGATIVE backtest edge
        # so we don't mislead the user. Per institutional_backtest.py deep-history
        # run (2026-05-10, 10yr of quarterly 13Fs pooled):
        # NEGATIVE-EDGE institutions (small persistent underperformance, large n):
        #   Third Point (Loeb)  -1.8pp / 37q / 177 buys
        #   Soros               -1.1pp / 38q / 567 buys
        # Scion (Burry) REMOVED from this set — single-quarter -7.7pp was noise;
        # deep history shows +2.2pp positive edge over 26 quarters / 75 buys.
        _NEGATIVE_EDGE_INSTITUTIONS = {"Third", "Soros"}
        if s_inst:
            def _label_with_edge(names: list[str]) -> str:
                """Format institution name list, flagging negative-edge ones."""
                out = []
                for n in names:
                    short = n.split()[0]
                    if short in _NEGATIVE_EDGE_INSTITUTIONS:
                        out.append(f"{short}*")    # asterisk = negative-edge institution
                    else:
                        out.append(short)
                return ", ".join(out)

            buyers  = [n.split("(")[0].strip() for n in s_inst.get("buying", [])[:2]]
            sellers = [n.split("(")[0].strip() for n in s_inst.get("selling", [])[:2]]
            if signal == "BUY" and buyers:
                inst_note = f"backed by {_label_with_edge(buyers)}"
            elif signal == "BUY" and sellers:
                inst_note = f"⚠ model bullish but {_label_with_edge(sellers)} exiting"
            elif signal == "SELL" and sellers:
                inst_note = f"exited by {_label_with_edge(sellers)}"
            elif signal == "SELL" and buyers:
                inst_note = f"⚠ model bearish but {_label_with_edge(buyers)} buying"
            # If any name has *, add tooltip-style explanation
            if inst_note and "*" in inst_note:
                inst_note += " (* = institution has negative backtest edge)"

        stop_loss = round(current_price - 2.0 * atr, 2)
        take_profit = round(current_price + 3.0 * atr, 2)

        dollar_amount, shares, position_pct = _position_size(
            today_prob, current_price, account_capital, risk_profile
        )

        # Build rationale from recent indicator values
        rationale_parts = []
        if "RSI_14" in df.columns:
            rsi = float(df["RSI_14"].iloc[-1])
            if rsi < 40:
                rationale_parts.append(f"RSI {rsi:.0f} (oversold)")
            elif rsi < 60:
                rationale_parts.append(f"RSI {rsi:.0f} (neutral)")
            else:
                rationale_parts.append(f"RSI {rsi:.0f} (overbought)")

        if "MACD_hist" in df.columns:
            hist = float(df["MACD_hist"].iloc[-1])
            prev_hist = float(df["MACD_hist"].iloc[-2]) if len(df) > 1 else hist
            if hist > 0 and prev_hist <= 0:
                rationale_parts.append("MACD bullish crossover")
            elif hist > prev_hist:
                rationale_parts.append("MACD momentum rising")

        if "ADX_14" in df.columns:
            adx = float(df["ADX_14"].iloc[-1])
            if adx > 25:
                rationale_parts.append(f"ADX {adx:.0f} (strong trend)")

        if "close_to_sma20" in df.columns:
            ratio = float(df["close_to_sma20"].iloc[-1])
            if ratio > 1.02:
                rationale_parts.append("above SMA-20")
            elif ratio < 0.98:
                rationale_parts.append("below SMA-20")

        if "BB_pct_b" in df.columns:
            bb = float(df["BB_pct_b"].iloc[-1])
            if bb < 0.2:
                rationale_parts.append("near Bollinger lower band")
            elif bb > 0.8:
                rationale_parts.append("near Bollinger upper band")

        if inst_note:
            rationale_parts.append(inst_note)
        rationale = "; ".join(rationale_parts) if rationale_parts else "ML signal only"

        # Top features (from ensemble feature importance if available)
        top_features = []
        try:
            for mr in ensemble.model_results:
                if hasattr(mr, "feature_importances") and mr.feature_importances:
                    top_features = list(mr.feature_importances.keys())[:3]
                    break
        except Exception:
            pass

        # TODO(live-calibration): when output/live_signal_performance.json accumulates
        # 50+ signals with resolved returns, refit isotonic calibration on live outcomes:
        #   from sklearn.isotonic import IsotonicRegression
        #   ir = IsotonicRegression(out_of_bounds="clip")
        #   ir.fit(conf_values, hit_labels)
        #   joblib.dump(ir, "output/live_calibration.pkl")
        # Then load it here and apply: today_prob = ir.predict([today_prob])[0]

        # 5d-horizon prediction (informational; does not affect BUY/SELL gates)
        prob_5d = None
        conf_5d_pct = None
        try:
            from multi_horizon import predict_5d
            prob_5d = predict_5d(ticker, df)
            if prob_5d is not None:
                conf_5d_pct = round(prob_5d * 100, 1)
        except Exception as _e5d:
            logger.debug("[SIGNAL] %s — 5d prediction unavailable: %s", ticker, _e5d)

        # PEAD score (informational; does not affect BUY/SELL gates)
        pead = None
        try:
            from earnings import post_earnings_drift_score as _pead_score
            pead = _pead_score(ticker)
        except Exception as _epead:
            logger.debug("[SIGNAL] %s — PEAD score unavailable: %s", ticker, _epead)

        return TickerSignal(
            ticker=ticker,
            account=account_key,
            account_label=account_label,
            signal=signal,
            confidence_pct=round(today_prob * 100, 1),
            current_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            rationale=rationale,
            top_features=top_features,
            dollar_amount=dollar_amount,
            shares=shares,
            position_pct=position_pct,
            ml_prob_5d=prob_5d,
            ml_confidence_5d_pct=conf_5d_pct,
            inst_score=_attr_inst_score,
            composite_score=_attr_composite_score,
            pead_score=pead,
        )

    except Exception as e:
        logger.error("[SIGNAL] %s failed: %s", ticker, e)
        return None


def run_train_mode(config: dict, epochs: int = 50) -> None:
    """Train and save models for all tickers across all accounts."""
    from data_pipeline import load_per_ticker_lookback

    end = datetime.today().strftime("%Y-%m-%d")
    default_start = (datetime.today() - timedelta(days=365 * TRAIN_LOOKBACK_YEARS)).strftime("%Y-%m-%d")

    all_tickers = set()
    for account_key, account in config.get("accounts", {}).items():
        for ticker in account.get("tickers", []):
            all_tickers.add(ticker)

    logger.info("Training %d tickers; default start=%s end=%s (per-ticker overrides may extend)",
                len(all_tickers), default_start, end)
    results = {"success": [], "failed": []}

    for ticker in sorted(all_tickers):
        lookback = load_per_ticker_lookback(ticker, TRAIN_LOOKBACK_YEARS)
        if lookback != TRAIN_LOOKBACK_YEARS:
            start = (datetime.today() - timedelta(days=365 * lookback)).strftime("%Y-%m-%d")
            logger.info("[TRAIN] %s — per-ticker lookback override: %dyr (start=%s)", ticker, lookback, start)
        else:
            start = default_start
        ok = _train_ticker(ticker, start, end, epochs=epochs)
        if ok:
            results["success"].append(ticker)
        else:
            results["failed"].append(ticker)

    logger.info("Training complete — %d succeeded, %d failed",
                len(results["success"]), len(results["failed"]))
    if results["failed"]:
        logger.warning("Failed: %s", results["failed"])


def _load_schwab_live_holdings(config: dict) -> dict[str, dict]:
    """
    Try to fetch live Schwab positions. Returns a mapping of
    account_key → {"tickers": [...], "cash": float, "positions": {ticker: shares}}
    Falls back to empty dict if Schwab auth is unavailable.
    """
    schwab_map = config.get("schwab_account_map", {})
    if not any(schwab_map.values()):
        return {}   # no hashes configured yet

    try:
        from schwab_client import get_schwab_holdings, SchwabAuthError
        raw = get_schwab_holdings()
    except SchwabAuthError as e:
        logger.warning("Schwab auth unavailable — using static holdings: %s", e)
        return {}
    except ImportError:
        logger.warning("schwab_client not installed (missing requests?) — skipping live holdings")
        return {}
    except Exception as e:
        logger.warning("Schwab API error — using static holdings: %s", e)
        return {}

    result = {}
    for account_key, acct_hash in schwab_map.items():
        if not acct_hash or acct_hash not in raw:
            continue
        live = raw[acct_hash]
        result[account_key] = {
            "tickers": live["tickers"],
            "positions": live["positions"],
            "cash": live["cash"],
            "total_value": live["total_value"],
        }
        logger.info(
            "[SCHWAB] %s — %d positions, cash $%.0f, total $%.0f",
            account_key, len(live["tickers"]), live["cash"], live["total_value"],
        )

    return result


def run_signal_mode(config: dict, dry_run: bool = False) -> DailyPayload:
    """Generate today's signals from cached models and send alerts."""
    from market_health import get_market_health
    from sec_monitor import run_institutional_monitor, format_institutional_summary, score_institutional_signal, get_institutional_ticker_sentiment
    from notifier import send_alert

    today = datetime.today().strftime("%Y-%m-%d")
    logger.info("=== Signal run for %s ===", today)

    # Market health
    logger.info("Fetching market health indicators...")
    health = get_market_health()
    logger.info("Market health: score=%.0f action=%s bubble=%s",
                health.score, health.action, health.bubble_risk)

    # HYSA tier monitor — crash dry-powder unlock status
    hysa_status: Optional[dict] = None
    if config.get("enable_hysa_monitor", True):
        try:
            from hysa_tier_monitor import should_deploy_today as _hysa_check
            hysa_status = _hysa_check()
            logger.info("HYSA tier monitor: %s (tier=%d, eligible=$%s)",
                        hysa_status["recommend"],
                        hysa_status["tier"],
                        f"{hysa_status['amount_eligible']:,.0f}")
        except Exception as _he:
            logger.warning("HYSA tier monitor failed (non-fatal): %s", _he)

    # Institutional flow (quarterly data — only refetch if stale)
    inst_cache = OUTPUT_DIR / "institutional_cache.json"
    inst_summary = ""
    inst_score = 50.0           # neutral default
    inst_breakdown: list[dict] = []
    inst_ticker_sentiment: dict = {}
    reports = []

    institutions = config.get("institutional_monitors", [])
    if institutions:
        if _cache_is_fresh(inst_cache, days=30):
            with open(inst_cache) as f:
                cached = json.load(f)
            inst_summary          = cached.get("summary", "")
            inst_score            = cached.get("crash_score", 50.0)
            inst_breakdown        = cached.get("breakdown", [])
            inst_ticker_sentiment = cached.get("ticker_sentiment", {})
            logger.info("Using cached institutional data (crash score=%.0f)", inst_score)
        else:
            logger.info("Fetching 13F institutional data...")
            reports = run_institutional_monitor(institutions)
            inst_summary          = format_institutional_summary(reports)
            inst_score, inst_breakdown = score_institutional_signal(reports)
            inst_ticker_sentiment = get_institutional_ticker_sentiment(reports)
            logger.info("Institutional crash score: %.0f/100 | ticker sentiment: %d tickers",
                        inst_score, len(inst_ticker_sentiment))
            with open(inst_cache, "w") as f:
                json.dump({
                    "summary":          inst_summary,
                    "crash_score":      inst_score,
                    "breakdown":        inst_breakdown,
                    "ticker_sentiment": inst_ticker_sentiment,
                    "fetched":          today,
                }, f, indent=2)

    # Political trades — fetch BEFORE blending so its score can contribute
    political_summary = ""
    political_score = 50.0
    political_breakdown: dict = {}
    political_ticker_sentiment: dict = {}
    try:
        from political_tracker import (get_political_trades, format_political_summary,
                                        score_political_signal, get_political_ticker_sentiment)
        logger.info("Fetching congressional trade disclosures...")
        political_data = get_political_trades(lookback_days=90)
        political_summary = format_political_summary(political_data)
        political_score, political_breakdown = score_political_signal(political_data)
        political_ticker_sentiment = get_political_ticker_sentiment(political_data)
        logger.info("Political crash signal: %.0f (ratio=%.2f, sell_heavy=%d, ai_net=$%.0f, %d ticker signals)",
                    political_score,
                    political_breakdown.get("ratio", 0),
                    political_breakdown.get("sell_heavy", 0),
                    political_breakdown.get("ai_net_flow", 0),
                    len(political_ticker_sentiment))
        # Cache the ticker sentiment for multi_factor.py to use
        with open(OUTPUT_DIR / "political_ticker_sentiment.json", "w") as f:
            json.dump(political_ticker_sentiment, f, indent=2)
    except Exception as e:
        logger.warning("Political tracker failed: %s", e)

    # Political enrichment — cohort flows, cluster buys, party aggregates (informational)
    try:
        from political_enriched import enrich_political_output
        _pol_enriched = enrich_political_output(asof_date=today)
        logger.info(
            "Political enrichment: %d cluster-buy tickers, ai_tech_90d=%s",
            len(_pol_enriched.get("cluster_buys", [])),
            _pol_enriched.get("summary", {}).get("ai_tech_90d_signal"),
        )
    except Exception as _e:
        logger.warning("Political enrichment failed: %s", _e)

    # Blend three signals into crash risk:
    #   - Market indicators (12-component model): 75%
    #   - 13F institutional flow:                 20%
    #   - Congressional trade aggregate:           5%  (narrow per design — noisy data)
    base_crash  = getattr(health, "crash_risk_score", 50.0)
    blended_crash_risk = round(0.75 * base_crash + 0.20 * inst_score + 0.05 * political_score, 1)
    logger.info("Crash risk: base=%.0f inst=%.0f political=%.0f blended=%.0f",
                base_crash, inst_score, political_score, blended_crash_risk)

    # Sector rotation playbook — detect leadership flips, suggest ETF rotations
    sector_rotation_recs: Optional[dict] = None
    try:
        from sector_rotation_playbook import generate_rotation_recommendations as _gen_rotation
        sector_rotation_recs = _gen_rotation(crash_score=blended_crash_risk)
        logger.info("Sector rotation: %d flip(s), %d recommendation(s)",
                    len(sector_rotation_recs.get("flips", [])),
                    len(sector_rotation_recs.get("recommendations", [])))
    except Exception as _sre:
        logger.warning("Sector rotation playbook failed (non-fatal): %s", _sre)

    # Drawdown alerts on held positions — cached for notifier + dashboard
    try:
        from drawdown_alerts import detect_held_drawdowns
        _dd_alerts = detect_held_drawdowns(config)
        _dd_dicts = [
            {"ticker": a.ticker, "current_price": a.current_price,
             "pct_1d": a.pct_1d, "pct_7d": a.pct_7d,
             "pct_from_90d_high": a.pct_from_90d_high,
             "severity": a.severity, "summary": a.summary}
            for a in _dd_alerts
        ]
        with open(OUTPUT_DIR / "drawdown_cache.json", "w") as f:
            json.dump(_dd_dicts, f, indent=2)
        major_count = sum(1 for a in _dd_alerts if a.severity == "MAJOR")
        if major_count > 0:
            logger.warning("🚨 %d MAJOR drawdown alerts on held positions", major_count)
    except Exception as e:
        logger.warning("Drawdown alerts failed: %s", e)

    # Regime detection on SPY — what market regime are we in right now?
    spy_regime = "UNKNOWN"
    spy_regime_id = -1
    try:
        from data_pipeline import fetch_ohlcv, compute_features
        from clustering import fit_regime_clusters
        end = datetime.today().strftime("%Y-%m-%d")
        start = (datetime.today() - timedelta(days=SIGNAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        spy_raw = fetch_ohlcv("SPY", start, end)
        if spy_raw is not None and not spy_raw.empty:
            spy_features = compute_features(spy_raw)
            if not spy_features.empty:
                regime_result = fit_regime_clusters(spy_features, n_clusters=5)
                spy_regime_id = int(regime_result.labels[-1])
                spy_regime = regime_result.regime_map.get(spy_regime_id, "UNKNOWN")
                logger.info("SPY current regime: %s (cluster %d)", spy_regime, spy_regime_id)
    except Exception as e:
        logger.warning("Regime detection failed: %s", e)

    # Attempt live Schwab position sync
    schwab_live = _load_schwab_live_holdings(config)
    if schwab_live:
        logger.info("Using live Schwab positions for %d accounts", len(schwab_live))
    else:
        logger.info("Using static holdings from universe.yaml (Schwab not connected or not configured)")

    # Batch-refresh earnings calendar once so all per-ticker gate checks see fresh data
    try:
        from earnings import fetch_earnings_calendar as _fetch_earnings_calendar
        _all_tickers = sorted({
            t
            for acct in config.get("accounts", {}).values()
            for t in acct.get("tickers", [])
        })
        _earnings_t0 = datetime.now()
        _fetch_earnings_calendar(_all_tickers, force_refresh=True)
        _earnings_elapsed = (datetime.now() - _earnings_t0).total_seconds()
        print(f"[SIGNAL] Refreshed earnings cache for {len(_all_tickers)} tickers ({_earnings_elapsed:.1f}s)")
    except Exception as _earnings_err:
        logger.warning("Earnings cache refresh failed (non-fatal): %s", _earnings_err)

    # Load trailing stop status once for attribution tagging (non-fatal)
    _trailing_status: dict[str, str] = {}
    try:
        _ts_path = Path(__file__).parent / "output" / "trailing_stops.json"
        if _ts_path.exists():
            _ts_data = json.loads(_ts_path.read_text(encoding="utf-8"))
            _trailing_status = {item["ticker"]: item.get("status", "") for item in _ts_data}
    except Exception as _ts_err:
        logger.debug("trailing_stops.json load failed (non-fatal): %s", _ts_err)

    # Signals per account
    signals: list[TickerSignal] = []
    seen: set[tuple] = set()   # deduplicate same ticker+account

    for account_key, account in config.get("accounts", {}).items():
        tickers = account.get("tickers", [])
        account_label = account.get("label", account_key)
        risk_profile = account.get("risk_tolerance", "moderate")

        # Live Schwab data takes precedence over static config for Fidelity accounts
        live = schwab_live.get(account_key, {})
        if live:
            account_capital = live.get("total_value", float(account.get("capital", 10_000)))
            current_holdings = set(live.get("tickers", []))
        else:
            account_capital = float(account.get("capital", 10_000))
            current_holdings = set(account.get("current_holdings", []))

        for ticker in tickers:
            key = (ticker, account_key)
            if key in seen:
                continue
            seen.add(key)

            if not _model_is_fresh(ticker):
                logger.debug("[SIGNAL] %s — model missing or stale; ML confidence will show N/A (inst_score gate still active)", ticker)

            sig = _get_signal(ticker, account_key, account_label,
                              account_capital=account_capital,
                              risk_profile=risk_profile,
                              inst_sentiment=inst_ticker_sentiment)
            if sig:
                sig.trailing_stop_status = _trailing_status.get(ticker) or None
                # SELL signals only apply to tickers actually held in the account
                if sig.signal == "SELL" and current_holdings and ticker not in current_holdings:
                    logger.debug("[SIGNAL] %s SELL skipped — not held in %s", ticker, account_key)
                    continue
                signals.append(sig)

    crash_risk = blended_crash_risk

    # Build set of tickers with TRIGGERED trailing stop and no re-entry clearance.
    # BUY signals into broken-thesis positions are suppressed until reentry_ok=True.
    _triggered_no_reentry: set[str] = set()
    try:
        _reentry_path = Path(__file__).parent / "output" / "trailing_stops_reentry.json"
        if _reentry_path.exists():
            _reentry_data = json.loads(_reentry_path.read_text(encoding="utf-8"))
            _triggered_no_reentry = {
                t for t, d in _reentry_data.items()
                if d.get("triggered_date") and not d.get("reentry_ok", False)
            }
            if _triggered_no_reentry:
                logger.info(
                    "Trailing stop gate: BUY suppressed for %d TRIGGERED tickers: %s",
                    len(_triggered_no_reentry), sorted(_triggered_no_reentry),
                )
    except Exception as _re:
        logger.warning("Failed to load trailing stop reentry state (non-fatal): %s", _re)

    def _is_actionable(s: TickerSignal) -> bool:
        if s.signal == "SELL":
            return True
        if s.signal == "BUY":
            # Suppress BUY for tickers with TRIGGERED trailing stop and no re-entry clearance.
            # Re-entry clears when price recovers 5%+ from the trigger low within 30 trading days.
            if s.ticker in _triggered_no_reentry:
                logger.info(
                    "[SIGNAL] %s BUY suppressed — trailing stop TRIGGERED, re-entry not yet cleared",
                    s.ticker,
                )
                return False
            # In high crash-risk environments, only pass very high-conviction buys
            if crash_risk >= 70 and s.confidence_pct < 72:
                logger.info("[SIGNAL] %s BUY suppressed — crash risk %.0f, confidence %.0f%%",
                            s.ticker, crash_risk, s.confidence_pct)
                return False
            if crash_risk >= 50 and s.confidence_pct < 65:
                logger.info("[SIGNAL] %s BUY suppressed — elevated crash risk %.0f, confidence %.0f%%",
                            s.ticker, crash_risk, s.confidence_pct)
                return False
            # Require minimum 1.5:1 R:R
            price = s.current_price
            if price > 0:
                upside = (s.take_profit - price) / price
                downside = (price - s.stop_loss) / price
                if downside > 0 and upside / downside < 1.5:
                    logger.info("[SIGNAL] %s BUY suppressed — R:R %.1f below 1.5 minimum",
                                s.ticker, upside / downside)
                    return False
            return True
        return False

    actionable = [s for s in signals if _is_actionable(s)]
    buy_count  = sum(1 for s in actionable if s.signal == "BUY")
    sell_count = sum(1 for s in actionable if s.signal == "SELL")
    logger.info("%d BUY, %d SELL signals out of %d tickers processed",
                buy_count, sell_count, len(signals))

    # Tax-aware routing — for each BUY signal, recommend which account to use.
    # READ-ONLY: recommendations only, no order execution.
    routing_map: dict[tuple, dict] = {}
    if buy_count > 0:
        try:
            from account_routing import compute_account_routing, format_routing_recommendation
            holdings_per_account = {}
            for acct_key, acct in config.get("accounts", {}).items():
                live = schwab_live.get(acct_key, {})
                holdings_per_account[acct_key] = {
                    "balance": live.get("total_value", float(acct.get("capital", 0))),
                    "tickers": list(live.get("tickers", acct.get("current_holdings", []))),
                }
            for sig in actionable:
                if sig.signal != "BUY":
                    continue
                rec = compute_account_routing(
                    sig.ticker,
                    holdings_per_account,
                    config=config,
                )
                routing_map[(sig.ticker, sig.account)] = {
                    "primary_account": rec.primary_account,
                    "primary_label": rec.primary_label,
                    "reason": rec.reason,
                    "alternates": rec.alternates,
                    "warnings": rec.warnings,
                }
                logger.info("[ROUTING] %s", format_routing_recommendation(rec))
        except Exception as _re:
            logger.warning("Account routing failed (non-fatal): %s", _re)

        # Position correlation gate (opt-in; default False per autonomy memo).
        # Augments routing_map BUYs with a correlation_check block + suggested
        # lower-correlation alternatives when avg pairwise corr >= threshold.
        if config.get("enable_correlation_gate", False) and routing_map:
            try:
                from correlation_gate import apply_to_routing as _apply_corr_gate
                cg_threshold = float(config.get("correlation_gate_threshold", 0.7))
                cg_lookback = int(config.get("correlation_gate_lookback", 120))
                _apply_corr_gate(
                    routing_map,
                    buy_signals=[s for s in actionable if s.signal == "BUY"],
                    holdings_per_account=holdings_per_account,
                    threshold=cg_threshold,
                    lookback=cg_lookback,
                )
                breached = sum(
                    1 for r in routing_map.values()
                    if r.get("correlation_check", {}).get("breach")
                )
                logger.info("Correlation gate: %d/%d BUYs breach %.2f threshold",
                            breached, len(routing_map), cg_threshold)
            except Exception as _cg_err:
                logger.warning("Correlation gate failed (non-fatal): %s", _cg_err)

    # Crash warning (from enhanced crash risk score)
    crash_warning = None
    crash_risk  = blended_crash_risk
    crash_label = getattr(health, "crash_risk_label", "")
    if crash_risk >= 70:
        crash_warning = (
            f"[!!] CRASH RISK {crash_label} (score {crash_risk:.0f}/100) -- "
            f"Buffett indicator, credit spreads, and consumer stress signals active. "
            f"Consider reducing equity exposure and increasing BND/TLT/cash."
        )
    elif crash_risk >= 50:
        crash_warning = (
            f"[!] CRASH RISK ELEVATED (score {crash_risk:.0f}/100) -- "
            f"Monitor Buffett indicator and credit spreads closely. "
            f"Reduce new position sizes in aggressive accounts."
        )

    # Bubble warning
    bubble_warning = None
    if health.bubble_risk == "HIGH":
        bubble_warning = (
            "[!] AI/TECH BUBBLE RISK HIGH -- VIX complacency + tech euphoria detected. "
            "Consider reducing position sizes and increasing BND/TLT allocation in IRAs."
        )
    elif health.bubble_risk == "MEDIUM" and health.tech_signal == "LEADING":
        bubble_warning = (
            "[!] Tech running hot vs S&P 500. Monitor concentration. "
            "TLT and BND serve as hedges if rotation begins."
        )

    # DCA reminder (first of month)
    dca_reminder = None
    if datetime.today().day <= 3:
        dp = config.get("dry_powder", {})
        monthly = dp.get("dca_monthly_target", 0)
        if monthly:
            dca_reminder = (
                f"[DCA] MONTHLY REMINDER -- Deploy ${monthly:,.0f} from HYSA savings. "
                f"Suggested: Roth IRA (QQQ/VGT) and Rollover IRA (VTI/SCHD). "
                f"Roth 2025 limit: $7,000/year."
            )

    payload = DailyPayload(
        date=today,
        market_health={
            # health score
            "score": health.score,
            "action": health.action,
            "summary": health.summary,
            # bubble risk + components
            "bubble_risk": health.bubble_risk,
            "vix": health.vix,
            "vix_signal": health.vix_signal,
            "yield_spread": health.yield_spread,
            "yield_signal": health.yield_signal,
            "tech_vs_spy_20d": health.tech_vs_spy_20d,
            "tech_signal": health.tech_signal,
            "gold_trend": health.gold_trend,
            "arkk_trend": health.arkk_trend,
            # crash risk score + components
            "crash_risk_score":          blended_crash_risk,
            "crash_risk_score_base":     getattr(health, "crash_risk_score", 0),
            "crash_risk_score_inst":     inst_score,
            "crash_risk_score_political": political_score,
            "political_breakdown":       political_breakdown,
            "crash_risk_label":          crash_label,
            "crash_risk_breakdown":      getattr(health, "crash_risk_breakdown", {}),
            "institutional_breakdown":   inst_breakdown,
            "buffett_indicator": getattr(health, "buffett_indicator", 0),
            "buffett_signal": getattr(health, "buffett_signal", ""),
            "credit_signal": getattr(health, "credit_signal", ""),
            "credit_spread_pct": getattr(health, "credit_spread_pct", 0),
            "cc_delinquency": getattr(health, "cc_delinquency", 0),
            "auto_delinquency": getattr(health, "auto_delinquency", 0),
            "savings_rate": getattr(health, "savings_rate", 0),
            "spy_above_200ma": getattr(health, "spy_above_200ma", True),
            "geopolitical_risk": getattr(health, "geopolitical_risk", 0),
            "gprc_signal": getattr(health, "gprc_signal", "UNKNOWN"),
            "yield_curve_t10y3m": getattr(health, "yield_curve_t10y3m", 0),
            "yield_curve_signal": getattr(health, "yield_curve_signal", "UNKNOWN"),
            "hy_credit_spread": getattr(health, "hy_credit_spread", 0),
            "hy_credit_signal": getattr(health, "hy_credit_signal", "UNKNOWN"),
            "jobless_claims": getattr(health, "jobless_claims", 0),
            "jobless_signal": getattr(health, "jobless_signal", "UNKNOWN"),
            "fed_net_liquidity": getattr(health, "fed_net_liquidity", 0),
            "fed_liquidity_signal": getattr(health, "fed_liquidity_signal", "UNKNOWN"),
            "real_yield_10y": getattr(health, "real_yield_10y", 0),
            "real_yield_signal": getattr(health, "real_yield_signal", "UNKNOWN"),
            "margin_debt": getattr(health, "margin_debt", 0),
            "margin_debt_signal": getattr(health, "margin_debt_signal", "UNKNOWN"),
            "spy_regime": spy_regime,
            "spy_regime_id": spy_regime_id,
            "sahm_rule": getattr(health, "sahm_rule", 0),
            "sahm_signal": getattr(health, "sahm_signal", "UNKNOWN"),
            "move_index": getattr(health, "move_index", 0),
            "move_signal": getattr(health, "move_signal", "UNKNOWN"),
        },
        institutional_summary=inst_summary,
        political_summary=political_summary,
        signals=actionable,
        dca_reminder=dca_reminder,
        bubble_warning=bubble_warning,
        crash_warning=crash_warning,
        hysa_status=hysa_status,
        sector_rotation_recommendations=sector_rotation_recs,
    )

    # Save payload
    payload_dict = _payload_to_dict(payload, routing_map=routing_map)
    try:
        from regime_aware_allocator import build_regime_payload
        vix_val = float(getattr(health, "vix", 18.0) or 18.0)
        recovery_active = bool(payload_dict.get("recovery_active", False))
        hysa_tier = int((hysa_status or {}).get("tier", 1)) if isinstance(hysa_status, dict) else 1
        payload_dict["regime_allocation"] = build_regime_payload(
            config, blended_crash_risk, vix_val, recovery_active, hysa_tier,
        )
    except Exception as _ra_err:
        logger.warning("regime_aware_allocator failed: %s", _ra_err)

    # V7 leveraged ETF sleeve state — operator-in-loop (no auto-execution).
    # Mirrors V4 cash-buffer pattern: compute state here, alert fires in notifier.py.
    try:
        lev_cfg = config.get("leveraged_etf", {})
        lev_enabled = lev_cfg.get("enabled", True)
        lev_ticker = lev_cfg.get("ticker", "TQQQ")
        lev_sleeve_pct = float(lev_cfg.get("sleeve_pct", 0.55))
        lev_vix_max = float(lev_cfg.get("vix_max", 18.0))
        _vix_now = float(getattr(health, "vix", 20.0) or 20.0)
        lev_active = lev_enabled and (_vix_now < lev_vix_max)
        payload_dict["v7_leverage_state"] = {
            "enabled": lev_enabled,
            "active": lev_active,
            "ticker": lev_ticker,
            "sleeve_pct": lev_sleeve_pct,
            "vix_max": lev_vix_max,
            "current_vix": _vix_now,
            "action": (
                f"VIX {_vix_now:.1f} < {lev_vix_max} — "
                f"SLEEVE ON: route {lev_sleeve_pct:.0%} of equity to {lev_ticker}"
                if lev_active else
                f"VIX {_vix_now:.1f} >= {lev_vix_max} — "
                f"SLEEVE OFF: exit {lev_ticker}, V5 signal-driven allocation"
            ),
        }
        logger.info(
            "V7 leverage state: %s (VIX %.1f vs threshold %.1f, ticker=%s, sleeve=%.0f%%)",
            "ACTIVE" if lev_active else "INACTIVE",
            _vix_now, lev_vix_max, lev_ticker, lev_sleeve_pct * 100,
        )
    except Exception as _lev_err:
        logger.warning("V7 leverage state computation failed (non-fatal): %s", _lev_err)

    out_path = OUTPUT_DIR / f"signals_{today}.json"
    with open(out_path, "w") as f:
        json.dump(payload_dict, f, indent=2)
    logger.info("Payload saved to %s", out_path)

    # ── Cooling period mark-passed (Task 5) ──────────────────────────────────
    # After a full signal cycle has completed, mark any applied-but-not-yet-cooled
    # promotion entries as cooling_passed = True. This is the ONLY place that
    # flips the cooling flag. Until it flips, the signal pipeline filters out
    # the ticker (see _gate_cooling_period below).
    _mark_cooling_passed_for_applied_promotions()

    # Form 4 discovery — opt-in only; default off (the operator reviews candidates first)
    if config.get("enable_form4_discovery", False):
        try:
            from form4_discovery import scan_form4_discovery_candidates
            f4_out = scan_form4_discovery_candidates()
            logger.info("Form4 discovery: %d candidates written", f4_out.get("candidates_count", 0))
        except Exception as _f4_err:
            logger.warning("Form4 discovery scan failed: %s", _f4_err)

    # Form 4 forward-signal collection (exp172) — paper-trade cluster signals
    # from today onward to accumulate an honest OOS sample (exp153a's historical
    # OOS was underpowered at W3 n=12). Collection only; NOT wired to BUY gate.
    if config.get("enable_form4_forward_collection", True):
        try:
            from form4_insider_signal import (
                collect_forward_signals as _f4_collect,
                record_signal_outcomes as _f4_record,
            )
            _new = _f4_collect()
            _filled = _f4_record()
            logger.info(
                "Form4 forward: +%d new signals; outcomes filled 5d=%d 20d=%d",
                _new, _filled["filled_5d"], _filled["filled_20d"],
            )
        except Exception as _ff_err:
            logger.warning("Form4 forward collection failed: %s", _ff_err)

    # Options-flow forward-feature collection (exp246) — yfinance option chains
    # have NO history, so skew/PC-ratio/IV-rank cannot be backfilled and a
    # historical backtest is impossible today. Accumulate a daily options-feature
    # snapshot per ticker (put/call OI+vol ratios, ~25d IV skew, ATM IV, term
    # slope, IV rank) + realized 5d/20d outcomes so a real OOS read materializes
    # in ~3-6 months. Collection only; NOT wired to BUY/SELL gate.
    if config.get("enable_options_forward_collection", True):
        try:
            from options_signal import (
                collect_options_features as _opt_collect,
                record_options_outcomes as _opt_record,
            )
            _on = _opt_collect()
            _of = _opt_record()
            logger.info(
                "Options forward: +%d snapshots; outcomes filled 5d=%d 20d=%d",
                _on, _of["filled_5d"], _of["filled_20d"],
            )
        except Exception as _oerr:
            logger.warning("Options forward collection failed: %s", _oerr)

    # V4 paper-trade forward-tracker (exp201) — snapshot today's V4 signals +
    # graduated cash-buffer band, resolve elapsed outcomes, roll up running
    # paper Sharpe / hit rate / vs-SPY. Bridge from backtest to real-money
    # confidence. COLLECTION ONLY; never places an order.
    if config.get("enable_v4_paper_tracker", True):
        try:
            from v4_paper_tracker import run_tracker as _v4_track
            _rec = _v4_track()
            logger.info(
                "V4 paper tracker: %d days, %d BUY paper trades, 5d hit=%s Sharpe5d=%s",
                _rec.get("days_tracked", 0), _rec.get("total_buy_paper_trades", 0),
                _rec.get("hit_rate_5d_pct"), _rec.get("paper_sharpe_5d"),
            )
        except Exception as _v4_err:
            logger.warning("V4 paper tracker failed: %s", _v4_err)

    if dry_run:
        logger.info("DRY RUN — skipping notification send")
        _print_payload(payload)
    else:
        send_alert(payload, config=config)

    return payload


def _mark_cooling_passed_for_applied_promotions() -> None:
    """Per discovery_engine cooling-period contract, after each full signal
    cycle we mark applied promotions as cooling_passed=True. Read-only with
    respect to discovery_engine.py (we touch promotion_queue.json directly to
    avoid creating an import dependency)."""
    queue_path = Path(__file__).parent / "output" / "promotion_queue.json"
    if not queue_path.exists():
        return
    try:
        queue = json.loads(queue_path.read_text())
    except Exception:
        return
    changed = False
    for e in queue:
        if e.get("applied") and not e.get("cooling_passed"):
            e["cooling_passed"] = True
            e["cooling_completed_at"] = datetime.now().isoformat()
            changed = True
    if changed:
        queue_path.write_text(json.dumps(queue, indent=2, default=str))
        logger.info("Cooling period passed for newly promoted tickers")


def _cache_is_fresh(path: Path, days: int) -> bool:
    if not path.exists():
        return False
    age = (datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)).days
    return age < days


def _payload_to_dict(payload: DailyPayload, routing_map: dict | None = None) -> dict:
    try:
        from signal_attribution import attribute_sell, attribute_buy as _attr_buy
        _attr_funcs = (attribute_sell, _attr_buy)
    except Exception:
        _attr_funcs = None

    signals_out = []
    for s in payload.signals:
        d = asdict(s)
        if routing_map and s.signal == "BUY":
            key = (s.ticker, s.account)
            if key in routing_map:
                d["routing_recommendation"] = routing_map[key]
        if _attr_funcs:
            try:
                if s.signal in ("SELL", "SELL_REVIEW"):
                    d["attribution"] = _attr_funcs[0](d)
                elif s.signal == "BUY":
                    d["attribution"] = _attr_funcs[1](d)
            except Exception:
                pass  # attribution is analytics; never block signal save
        signals_out.append(d)
    return {
        "date": payload.date,
        "market_health": payload.market_health,
        "institutional_summary": payload.institutional_summary,
        "political_summary": payload.political_summary,
        "signals": signals_out,
        "dca_reminder": payload.dca_reminder,
        "bubble_warning": payload.bubble_warning,
        "crash_warning": payload.crash_warning,
        "hysa_status": payload.hysa_status,
        "sector_rotation_recommendations": payload.sector_rotation_recommendations,
    }


def _print_payload(payload: DailyPayload) -> None:
    mh = payload.market_health
    print(f"\n{'=' * 60}")
    print(f"DAILY SIGNALS — {payload.date}")
    print(f"Market health : {mh['score']:.0f}/100  action={mh['action']}  bubble={mh['bubble_risk']}")
    crash_score = mh.get('crash_risk_score', 0)
    buffett = mh.get('buffett_indicator', 0)
    print(f"Crash risk    : {crash_score:.0f}/100  [{mh.get('crash_risk_label', '')}]")
    if buffett:
        print(f"Buffett indic.: {buffett:.0f}%  [{mh.get('buffett_signal', '')}]  "
              f"(>160% = extreme overvaluation)")
    print(f"{'=' * 60}")
    if payload.crash_warning:
        print(f"\n{payload.crash_warning}")
    if payload.bubble_warning:
        print(f"\n{payload.bubble_warning}")
    if payload.institutional_summary:
        print(f"\n--- 13F Institutional Flow ---\n{payload.institutional_summary}")
    if payload.political_summary:
        print(f"\n--- Congressional Trades ---\n{payload.political_summary}")
    if not payload.signals:
        print("\nNo actionable signals today (all HOLD).")
    else:
        print(f"\n--- Signals ---")
    for s in payload.signals:
        action_line = (
            f"  --> BUY ${s.dollar_amount:,.0f} ({s.shares} shares, {s.position_pct:.1f}% of account)"
            if s.signal == "BUY" else
            f"  --> SELL / EXIT ({s.shares} shares @ ${s.current_price:.2f})"
        )
        print(f"\n{s.signal} {s.ticker} @ ${s.current_price:.2f}  [{s.account_label}]")
        print(action_line)
        print(f"  Confidence: {s.confidence_pct:.1f}%  |  Stop: ${s.stop_loss:.2f}  |  Target: ${s.take_profit:.2f}")
        print(f"  Why: {s.rationale}")
    if payload.dca_reminder:
        print(f"\n{payload.dca_reminder}")
    print()


def main():
    parser = argparse.ArgumentParser(description="ML Stock Alert Runner")
    parser.add_argument("--mode", choices=["train", "signal"], default="signal")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print payload without sending notifications")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs (train mode only)")
    parser.add_argument("--config", default="universe.yaml",
                        help="Universe config file")
    parser.add_argument("--paper", action="store_true",
                        help="Also run paper trading simulation after signal mode")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.mode == "train":
        run_train_mode(config, epochs=args.epochs)
    else:
        payload = run_signal_mode(config, dry_run=args.dry_run)
        # Paper trading — additive, never affects real signals
        run_paper = args.paper or os.environ.get("POCKET_QUANT_PAPER", "").strip() == "1"
        if run_paper:
            try:
                from paper_trading import daily_paper_run
                today = datetime.today().strftime("%Y-%m-%d")
                signals = [s if isinstance(s, dict) else asdict(s) for s in payload.signals]
                daily_paper_run(today, signals)
            except Exception as _pe:
                logger.warning("Paper trading run failed (non-fatal): %s", _pe)


if __name__ == "__main__":
    main()
