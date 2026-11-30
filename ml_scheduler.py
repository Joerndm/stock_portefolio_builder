"""
ML Scheduler Daemon

Runs continuous data refresh -> train -> predict cycles inside the ml-scheduler
container so the pipeline keeps itself fresh while the Docker stack is online.
Each phase delegates freshness checks to the existing pipeline entry points:

  - StockDataOrchestrator.run() incrementally refreshes tracked database tickers
    and market indices (skipping tickers whose prices/quarterly reports are
    already fresh), or runs full index discovery when the database is empty or
    DATA_REFRESH_UPDATE_ONLY=false.
  - model_trainer.run_model_training() trains untrained tickers first,
    then retrains tickers whose models are older than TRAIN_MAX_AGE_DAYS,
    and skips everything that is fresh.
  - price_predictor.run_predictions() regenerates predictions older than
    PREDICT_MAX_AGE_DAYS and skips fresh ones.

Because each phase is incremental/no-op for fresh tickers, running the cycle
frequently is cheap: a cycle where nothing is stale finishes quickly.

Configuration (environment variables, all optional):

  SCHEDULER_INTERVAL_HOURS   Hours between cycle starts (default: 6)
  DATA_REFRESH_ENABLED       Refresh stock prices/financials/ratios before ML
                             phases (default: true)
  DATA_REFRESH_WORKERS       Parallel worker threads for data refresh (default: 3)
  DATA_REFRESH_UPDATE_ONLY   Update tracked DB tickers + market indices only;
                             set false to also run monthly Wikipedia index
                             constituent discovery (default: true)
  TRAIN_MAX_AGE_DAYS         Retrain models older than this (default: 30)
  PREDICT_MAX_AGE_DAYS       Regenerate predictions older than this (default: 1)
  MAX_STOCKS_PER_CYCLE       Cap tickers trained per cycle; unset = no cap.
                             Useful to spread a large backlog across cycles
                             instead of one multi-day marathon.
  SCHEDULER_RUN_ON_START     Run a cycle immediately on boot (default: true)

Run manually:      python ml_scheduler.py
Run via compose:   see the ml-scheduler service in docker-compose.yml

The daemon handles SIGTERM/SIGINT so `docker compose stop` shuts it down
cleanly between phases instead of killing a cycle mid-write.
"""
import logging
import os
import signal
import threading
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ml_scheduler")

# Event used both for graceful shutdown and as an interruptible sleep
_shutdown = threading.Event()


def _handle_signal(signum, frame):  # noqa: ARG001 (frame required by signal API)
    logger.info("Received signal %s — shutting down after current phase.", signum)
    _shutdown.set()


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r, using default %s", name, raw, default)
        return default


def _env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _run_data_refresh(workers=3, update_only=True):
    """Run incremental stock data refresh (tracked DB tickers + market indices)."""
    import db_interactions  # pylint: disable=import-outside-toplevel
    from blacklist_manager import filter_blacklisted  # pylint: disable=import-outside-toplevel
    from dynamic_index_fetcher import MARKET_INDICES  # pylint: disable=import-outside-toplevel
    from stock_orchestrator import StockDataOrchestrator  # pylint: disable=import-outside-toplevel

    worker_count = max(1, workers)
    orchestrator = StockDataOrchestrator(include_market_indices=True)
    if orchestrator.db_con is None:
        raise RuntimeError("StockDataOrchestrator could not connect to database.")

    tickers = None
    retry_stale = None
    if update_only:
        db_tickers = db_interactions.import_ticker_list()
        if db_tickers:
            combined = list(dict.fromkeys(list(db_tickers) + list(MARKET_INDICES.values())))
            tickers = filter_blacklisted(combined)
            retry_stale = True
        else:
            logger.info(
                "No tickers in database yet — falling back to index discovery."
            )

    return orchestrator.run(
        tickers=tickers,
        force_full=False,
        prefer_ttm=True,
        parallel=worker_count > 1,
        max_workers=worker_count,
        retry_stale=retry_stale,
    )


def run_cycle(  # pylint: disable=too-many-arguments
    train_max_age_days,
    predict_max_age_days,
    max_stocks,
    *,
    data_refresh_enabled=True,
    data_refresh_workers=3,
    data_refresh_update_only=True,
):
    """Run one data refresh -> train -> predict cycle.

    Each phase is isolated so a failure in one does not prevent the others,
    and no failure kills the daemon.
    """
    # --- Phase 1: stock data refresh ---
    if data_refresh_enabled and not _shutdown.is_set():
        logger.info(
            "Phase 1/3: stock data refresh (workers=%s, update_only=%s)",
            data_refresh_workers,
            data_refresh_update_only,
        )
        try:
            summary = _run_data_refresh(
                workers=data_refresh_workers,
                update_only=data_refresh_update_only,
            )
            logger.info("Data refresh phase finished: %s", summary)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Data refresh phase failed — continuing to training phase."
            )
    elif not data_refresh_enabled:
        logger.info("Phase 1/3: stock data refresh skipped (DATA_REFRESH_ENABLED=false)")

    # --- Phase 2: training (includes the retrain-relevance check) ---
    if not _shutdown.is_set():
        logger.info(
            "Phase 2/3: model training (max age %sd, max stocks %s)",
            train_max_age_days,
            max_stocks if max_stocks else "unlimited",
        )
        try:
            from model_trainer import run_model_training  # pylint: disable=import-outside-toplevel
            summary = run_model_training(
                max_model_age_days=train_max_age_days,
                max_stocks=max_stocks,
            )
            logger.info("Training phase finished: %s", summary)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Training phase failed — continuing to prediction phase.")

    # --- Phase 3: predictions ---
    if not _shutdown.is_set():
        logger.info("Phase 3/3: predictions (max age %sd)", predict_max_age_days)
        try:
            from price_predictor import run_predictions  # pylint: disable=import-outside-toplevel
            summary = run_predictions(
                max_prediction_age_days=predict_max_age_days,
            )
            logger.info("Prediction phase finished: %s", summary)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Prediction phase failed — will retry next cycle.")


def main():
    """Run the continuous scheduler loop until SIGTERM/SIGINT."""
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    interval_hours = _env_int("SCHEDULER_INTERVAL_HOURS", 6)
    data_refresh_enabled = _env_bool("DATA_REFRESH_ENABLED", True)
    data_refresh_workers = max(1, _env_int("DATA_REFRESH_WORKERS", 3))
    data_refresh_update_only = _env_bool("DATA_REFRESH_UPDATE_ONLY", True)
    train_max_age_days = _env_int("TRAIN_MAX_AGE_DAYS", 30)
    predict_max_age_days = _env_int("PREDICT_MAX_AGE_DAYS", 1)
    max_stocks = _env_int("MAX_STOCKS_PER_CYCLE", 0) or None
    run_on_start = _env_bool("SCHEDULER_RUN_ON_START", True)

    logger.info(
        "ML scheduler starting: every %sh | data refresh: %s (workers=%s, update_only=%s) | "
        "retrain models > %sd old | refresh predictions > %sd old | max stocks/cycle: %s",
        interval_hours,
        "enabled" if data_refresh_enabled else "disabled",
        data_refresh_workers,
        data_refresh_update_only,
        train_max_age_days,
        predict_max_age_days,
        max_stocks if max_stocks else "unlimited",
    )

    first = True
    while not _shutdown.is_set():
        if first and not run_on_start:
            first = False
        else:
            first = False
            started = datetime.now()
            logger.info("=" * 60)
            logger.info("Cycle starting at %s", started.strftime("%Y-%m-%d %H:%M:%S"))
            run_cycle(
                train_max_age_days,
                predict_max_age_days,
                max_stocks,
                data_refresh_enabled=data_refresh_enabled,
                data_refresh_workers=data_refresh_workers,
                data_refresh_update_only=data_refresh_update_only,
            )
            elapsed = datetime.now() - started
            logger.info("Cycle finished in %s", str(elapsed).split(".", maxsplit=1)[0])

        if _shutdown.is_set():
            break

        next_run = datetime.now() + timedelta(hours=interval_hours)
        logger.info(
            "Sleeping until ~%s (interval %sh). Ctrl+C / compose stop to exit.",
            next_run.strftime("%Y-%m-%d %H:%M"),
            interval_hours,
        )
        # Interruptible sleep: wakes immediately on shutdown signal
        _shutdown.wait(timeout=interval_hours * 3600)

    logger.info("ML scheduler stopped cleanly.")


if __name__ == "__main__":
    main()
