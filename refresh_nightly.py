"""
refresh_nightly.py -- full daily automation entrypoint.

Runs all pipeline steps in sequence, logs to output/nightly_refresh_<date>.log.
Designed for Windows Task Scheduler or cron invocation.

Usage:
  python refresh_nightly.py
  python refresh_nightly.py --dry-run
  python refresh_nightly.py --skip-train --skip-notifier
  python refresh_nightly.py --force

Exit codes:
  0 = PASS
  1 = PASS_WITH_WARNINGS
  2 = FAILED_PARTIAL
  3 = FAILED
"""

import argparse
import importlib.util
import json
import logging
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).parent
OUTPUT_DIR = REPO_ROOT / "output"
MODELS_DIR = REPO_ROOT / "models"
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

STATUS_PASS = "PASS"
STATUS_PASS_WARNINGS = "PASS_WITH_WARNINGS"
STATUS_FAILED_PARTIAL = "FAILED_PARTIAL"
STATUS_FAILED = "FAILED"

EXIT_CODES = {
    STATUS_PASS: 0,
    STATUS_PASS_WARNINGS: 1,
    STATUS_FAILED_PARTIAL: 2,
    STATUS_FAILED: 3,
}

TOTAL_STEPS = 7


def _setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(exist_ok=True)
    logger = logging.getLogger("refresh_nightly")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s -- %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def _models_older_than_days(days: int) -> bool:
    """Return True if oldest model file is > days old (triggers retrain)."""
    if not MODELS_DIR.exists():
        return True
    model_files = list(MODELS_DIR.rglob("*.pkl")) + list(MODELS_DIR.rglob("*.keras"))
    if not model_files:
        return True
    oldest_mtime = min(f.stat().st_mtime for f in model_files)
    age_days = (datetime.now().timestamp() - oldest_mtime) / 86400
    return age_days > days


def _should_train(skip_train: bool) -> tuple[bool, str]:
    """Return (should_train, reason)."""
    if skip_train:
        return False, "--skip-train flag set"
    if date.today().weekday() == 4:  # Friday = 4
        return True, "today is Friday (weekly retrain day)"
    if _models_older_than_days(7):
        return True, "oldest model > 7 days old (stale)"
    return False, "not Friday and models are fresh"


def _run_subprocess(cmd: list, logger: logging.Logger, dry_run: bool) -> tuple[bool, str]:
    """Run a subprocess command, capture output, return (success, output_summary)."""
    cmd_str = " ".join(str(c) for c in cmd)
    if dry_run:
        logger.info("[DRY-RUN] Would run: %s", cmd_str)
        return True, f"dry-run: {cmd_str}"
    logger.info("Running: %s", cmd_str)
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.stdout:
            logger.debug("stdout: %s", result.stdout.strip()[-2000:])
        if result.stderr:
            logger.debug("stderr: %s", result.stderr.strip()[-2000:])
        success = result.returncode == 0
        if not success:
            logger.warning("Command exited %d: %s", result.returncode, cmd_str)
        return success, result.stdout.strip()[-500:] if result.stdout else ""
    except Exception as exc:
        logger.error("Subprocess error: %s", exc)
        return False, str(exc)


def _step_pipeline_health_pre(logger: logging.Logger, dry_run: bool) -> dict:
    """Step 1: Pipeline health pre-check."""
    logger.info("=== STEP 1/7: Pipeline health pre-check ===")
    if dry_run:
        logger.info("[DRY-RUN] Would call check_pipeline_health()")
        return {"name": "health_pre", "status": "GREEN", "detail": "dry-run", "passed": True, "abort": False}
    try:
        import pipeline_health as ph
        result = ph.check_pipeline_health()
        status = result["status"]
        logger.info("Pipeline health pre-check: %s -- %s", status, result["summary"])
        abort = status == "RED"
        if abort:
            logger.error("Pre-check RED -- aborting pipeline to avoid running on broken state")
        return {"name": "health_pre", "status": status, "detail": result["summary"],
                "passed": status != "RED", "abort": abort}
    except Exception as exc:
        logger.error("Health pre-check failed: %s", exc)
        return {"name": "health_pre", "status": "RED", "detail": str(exc), "passed": False, "abort": True}


def _step_signal_pipeline(logger: logging.Logger, dry_run: bool) -> dict:
    """Step 2: Refresh signals via runner.py --mode signal."""
    logger.info("=== STEP 2/7: Refresh signal pipeline ===")
    success, out = _run_subprocess([PYTHON, REPO_ROOT / "runner.py", "--mode", "signal"], logger, dry_run)
    detail = f"runner.py --mode signal {'OK' if success else 'FAILED'}"
    logger.info(detail)
    return {"name": "signal_pipeline", "status": "GREEN" if success else "RED",
            "detail": detail, "passed": success}


def _step_ml_retrain(logger: logging.Logger, dry_run: bool, skip_train: bool) -> dict:
    """Step 3: ML retrain if Friday or models stale."""
    logger.info("=== STEP 3/7: ML retrain check ===")
    should, reason = _should_train(skip_train)
    if not should:
        logger.info("Skipping retrain: %s", reason)
        return {"name": "ml_retrain", "status": "GREEN", "detail": f"skipped -- {reason}", "passed": True}
    logger.info("Retrain triggered: %s (estimated 20-30 min)", reason)
    success, out = _run_subprocess([PYTHON, REPO_ROOT / "runner.py", "--mode", "train"], logger, dry_run)
    detail = f"runner.py --mode train {'OK' if success else 'FAILED'} ({reason})"
    logger.info(detail)
    return {"name": "ml_retrain", "status": "GREEN" if success else "RED",
            "detail": detail, "passed": success}


def _step_tomorrow_plan(logger: logging.Logger, dry_run: bool) -> dict:
    """Step 4: Regenerate TOMORROW_PLAN.md from today's signals."""
    logger.info("=== STEP 4/7: TOMORROW_PLAN.md refresh ===")
    if dry_run:
        logger.info("[DRY-RUN] Would regenerate TOMORROW_PLAN.md from signals")
        return {"name": "tomorrow_plan", "status": "GREEN", "detail": "dry-run", "passed": True}
    try:
        today_str = date.today().isoformat()
        signals_path = OUTPUT_DIR / f"signals_{today_str}.json"
        if not signals_path.exists():
            logger.warning("signals_%s.json not found; skipping TOMORROW_PLAN", today_str)
            return {"name": "tomorrow_plan", "status": "YELLOW",
                    "detail": f"signals_{today_str}.json missing; plan not updated", "passed": True}

        with open(signals_path, encoding="utf-8") as f:
            payload = json.load(f)

        universe_path = REPO_ROOT / "universe.yaml"
        import yaml
        with open(universe_path, encoding="utf-8") as f:
            universe = yaml.safe_load(f)

        from today_recommendation import generate_recommendation
        signals = payload.get("signals", [])
        triage_count = sum(1 for s in signals if s.get("signal") == "SELL")
        dca_high_count = sum(1 for s in signals if s.get("signal") == "BUY")
        dca_new_count = dca_high_count  # conservative: treat all BUY as new candidates

        rec = generate_recommendation(payload, universe, triage_count, dca_high_count, dca_new_count)

        plan_path = REPO_ROOT / "TOMORROW_PLAN.md"
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        tomorrow_str = date.today().isoformat()

        lines = [
            f"# Tomorrow's Execution Plan -- {tomorrow_str} (generated {generated_at})",
            "",
            f"**Status:** Automated nightly refresh.",
            f"**Posture:** {rec['posture']}",
            f"**Headline:** {rec['headline']}",
            "",
            "## Actions",
            "",
        ]
        for i, action in enumerate(rec["actions"], 1):
            lines.append(f"{i}. {action}")
        lines.append("")
        lines.append("## Rationale")
        lines.append("")
        for point in rec["rationale"]:
            lines.append(f"- {point}")
        lines.append("")
        ctx = rec.get("context", {})
        lines.append("## Context")
        lines.append("")
        lines.append(f"- Crash score: {ctx.get('crash_score', 'N/A'):.0f} ({ctx.get('crash_band', 'N/A')})")
        lines.append(f"- Regime: {ctx.get('regime', 'N/A')}")
        lines.append(f"- Triage signals: {ctx.get('triage_count', 0)}")
        lines.append(f"- DCA candidates: {ctx.get('dca_high_count', 0)}")
        lines.append(f"- Earnings imminent (held): {ctx.get('earnings_imminent_held', 0)}")
        lines.append("")

        plan_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("TOMORROW_PLAN.md written (%d actions, posture=%s)", len(rec["actions"]), rec["posture"])
        return {"name": "tomorrow_plan", "status": "GREEN",
                "detail": f"written: posture={rec['posture']}, {len(rec['actions'])} actions", "passed": True}
    except Exception as exc:
        logger.error("TOMORROW_PLAN generation failed: %s", exc)
        return {"name": "tomorrow_plan", "status": "YELLOW", "detail": str(exc), "passed": True}


def _step_drift_detector(logger: logging.Logger, dry_run: bool) -> dict:
    """Step 5: Drift detector check."""
    logger.info("=== STEP 5/7: Drift detector ===")
    drift_path = REPO_ROOT / "drift_detector.py"
    if not drift_path.exists():
        logger.info("drift_detector.py not found; skipping (not yet deployed)")
        return {"name": "drift_detector", "status": "GREEN",
                "detail": "skipped -- drift_detector.py not found", "passed": True, "alert": False}
    if dry_run:
        logger.info("[DRY-RUN] Would run drift_detector.py")
        return {"name": "drift_detector", "status": "GREEN", "detail": "dry-run", "passed": True, "alert": False}
    try:
        spec = importlib.util.spec_from_file_location("drift_detector", drift_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, "check_drift"):
            result = module.check_drift()
            status = result.get("status", "GREEN")
            detail = result.get("summary", str(result))
        elif hasattr(module, "run_drift_check"):
            result = module.run_drift_check()
            status = result.get("status", "GREEN")
            detail = result.get("summary", str(result))
        else:
            logger.info("drift_detector.py has no check_drift/run_drift_check; running as subprocess")
            proc = subprocess.run(
                [PYTHON, drift_path], capture_output=True, text=True,
                encoding="utf-8", errors="replace"
            )
            # Exit codes: 0=GREEN, 1=YELLOW, 2=RED, 3=INSUFFICIENT_HISTORY, 4=WATCH
            # Only returncode 2 (RED) triggers an alert
            _rc_map = {0: "GREEN", 1: "YELLOW", 2: "RED", 3: "GREEN", 4: "GREEN"}
            status = _rc_map.get(proc.returncode, "RED")
            detail = proc.stdout.strip()[-300:] or proc.stderr.strip()[-300:]
        alert = status == "RED"
        logger.info("Drift detector: %s -- %s", status, detail)
        return {"name": "drift_detector", "status": status, "detail": detail,
                "passed": True, "alert": alert}
    except Exception as exc:
        logger.warning("Drift detector error (non-blocking): %s", exc)
        return {"name": "drift_detector", "status": "YELLOW", "detail": str(exc),
                "passed": True, "alert": False}


def _step_health_post(logger: logging.Logger, dry_run: bool) -> dict:
    """Step 6: Pipeline health post-check."""
    logger.info("=== STEP 6/7: Pipeline health post-check ===")
    if dry_run:
        logger.info("[DRY-RUN] Would call check_pipeline_health()")
        return {"name": "health_post", "status": "GREEN", "detail": "dry-run", "passed": True}
    try:
        import pipeline_health as ph
        result = ph.check_pipeline_health()
        status = result["status"]
        logger.info("Pipeline health post-check: %s -- %s", status, result["summary"])
        return {"name": "health_post", "status": status, "detail": result["summary"],
                "passed": status in ("GREEN", "YELLOW")}
    except Exception as exc:
        logger.error("Health post-check failed: %s", exc)
        return {"name": "health_post", "status": "RED", "detail": str(exc), "passed": False}


def _step_notifier(logger: logging.Logger, dry_run: bool, skip_notifier: bool,
                   drift_alert: bool) -> dict:
    """Step 7: Send daily digest."""
    logger.info("=== STEP 7/7: Notifier digest ===")
    if skip_notifier:
        logger.info("Skipping notifier: --skip-notifier flag set")
        return {"name": "notifier", "status": "GREEN", "detail": "skipped -- --skip-notifier", "passed": True}
    if dry_run:
        logger.info("[DRY-RUN] Would call notifier.send_alert() with today's payload")
        return {"name": "notifier", "status": "GREEN", "detail": "dry-run", "passed": True}
    try:
        today_str = date.today().isoformat()
        signals_path = OUTPUT_DIR / f"signals_{today_str}.json"
        if not signals_path.exists():
            logger.warning("signals_%s.json not found; skipping notifier", today_str)
            return {"name": "notifier", "status": "YELLOW",
                    "detail": f"signals_{today_str}.json missing; digest not sent", "passed": True}
        with open(signals_path, encoding="utf-8") as f:
            payload = json.load(f)
        if drift_alert:
            logger.warning("Drift detector RED -- injecting drift alert into digest")
            warnings = payload.setdefault("warnings", [])
            warnings.append("DRIFT ALERT: Live performance degraded vs baseline. Review drift_detector output.")
        from notifier import send_alert
        send_alert(payload)
        logger.info("Digest sent successfully")
        return {"name": "notifier", "status": "GREEN", "detail": "digest sent", "passed": True}
    except Exception as exc:
        logger.error("Notifier failed: %s", exc)
        return {"name": "notifier", "status": "YELLOW", "detail": str(exc), "passed": True}


def _overall_status(results: list[dict]) -> str:
    statuses = [r["status"] for r in results]
    passed = all(r["passed"] for r in results)
    if not passed:
        if any(s == "RED" for s in statuses):
            return STATUS_FAILED_PARTIAL
        return STATUS_FAILED_PARTIAL
    if any(s in ("RED", "YELLOW") for s in statuses):
        return STATUS_PASS_WARNINGS
    return STATUS_PASS


def run_refresh(dry_run: bool = False, skip_train: bool = False,
                skip_notifier: bool = False) -> tuple[str, list[dict]]:
    """
    Run all nightly refresh steps. Returns (overall_status, step_results).

    step_results: list of dicts with keys: name, status, detail, passed.
    """
    today_str = date.today().isoformat()
    log_path = OUTPUT_DIR / f"nightly_refresh_{today_str}.log"
    logger = _setup_logging(log_path)

    logger.info("=== Nightly refresh starting (%s) ===", today_str)
    if dry_run:
        logger.info("DRY-RUN mode -- no commands will execute")

    results: list[dict] = []

    # Step 1: Pre-check
    pre = _step_pipeline_health_pre(logger, dry_run)
    results.append(pre)
    if pre.get("abort") and not dry_run:
        logger.error("Aborting early: pipeline health pre-check is RED")
        # Fill remaining steps as skipped
        skipped = {"status": "GREEN", "detail": "skipped (pre-check abort)", "passed": True}
        for name in ["signal_pipeline", "ml_retrain", "tomorrow_plan",
                     "drift_detector", "health_post", "notifier"]:
            results.append({**skipped, "name": name})
        overall = STATUS_FAILED
        _print_summary(logger, overall, results, today_str)
        return overall, results

    # Step 2: Signal pipeline
    results.append(_step_signal_pipeline(logger, dry_run))

    # Step 3: ML retrain
    results.append(_step_ml_retrain(logger, dry_run, skip_train))

    # Step 4: TOMORROW_PLAN
    results.append(_step_tomorrow_plan(logger, dry_run))

    # Step 5: Drift detector
    drift_result = _step_drift_detector(logger, dry_run)
    results.append(drift_result)
    drift_alert = drift_result.get("alert", False)

    # Step 6: Health post-check
    results.append(_step_health_post(logger, dry_run))

    # Step 7: Notifier
    results.append(_step_notifier(logger, dry_run, skip_notifier, drift_alert))

    overall = _overall_status(results)
    _print_summary(logger, overall, results, today_str)
    return overall, results


def _print_summary(logger: logging.Logger, overall: str, results: list[dict], today_str: str) -> None:
    completed = sum(1 for r in results if r["passed"])
    red_alerts = [r for r in results if r["status"] == "RED"]

    logger.info("")
    logger.info("=" * 60)
    logger.info("NIGHTLY REFRESH SUMMARY -- %s", today_str)
    logger.info("Status:     %s", overall)
    logger.info("Steps done: %d/%d", completed, TOTAL_STEPS)
    if red_alerts:
        logger.info("RED alerts:")
        for r in red_alerts:
            logger.info("  [RED] %s: %s", r["name"], r["detail"])
    logger.info("=" * 60)

    # Also print to stdout cleanly (in case logger output is captured)
    print("")
    print("=" * 60)
    print(f"NIGHTLY REFRESH SUMMARY -- {today_str}")
    print(f"Status:     {overall}")
    print(f"Steps done: {completed}/{TOTAL_STEPS}")
    for r in results:
        indicator = "[OK]  " if r["passed"] else "[FAIL]"
        print(f"  {indicator} {r['name']:20s}  {r['status']:8s}  {r['detail'][:60]}")
    if red_alerts:
        print("RED alerts:")
        for r in red_alerts:
            print(f"  [RED] {r['name']}: {r['detail']}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Nightly pipeline refresh entrypoint")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would run without executing")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip ML retrain even if Friday or models stale")
    parser.add_argument("--skip-notifier", action="store_true",
                        help="Skip sending email/SMS digest")
    parser.add_argument("--force", action="store_true",
                        help="Ignore dry-run safety; force execution (same as no --dry-run)")
    args = parser.parse_args()

    dry_run = args.dry_run and not args.force

    overall, _ = run_refresh(
        dry_run=dry_run,
        skip_train=args.skip_train,
        skip_notifier=args.skip_notifier,
    )
    return EXIT_CODES.get(overall, 2)


if __name__ == "__main__":
    sys.exit(main())
