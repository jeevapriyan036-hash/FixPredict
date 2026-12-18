"""Background scheduler for periodic complaint re-scoring using APScheduler."""
from __future__ import annotations

import logging
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler

from services.scoring import rescore_all_open_complaints

logger = logging.getLogger(__name__)

_scheduler: Optional[BackgroundScheduler] = None


def start_rescore_scheduler(app) -> Optional[BackgroundScheduler]:
    """Start APScheduler hourly re-scoring job unless disabled or already running."""
    global _scheduler
    if not app.config.get("ENABLE_SCHEDULER", True) or app.config.get("TESTING", False):
        return None
    if _scheduler is not None and _scheduler.running:
        return _scheduler

    interval_minutes = int(app.config.get("RESCORE_INTERVAL_MINUTES", 60))
    db_path = app.config["DATABASE_PATH"]

    def _job():
        try:
            summary = rescore_all_open_complaints(db_path=db_path)
            logger.info("Scheduled re-score complete: %s", summary)
        except Exception:
            logger.exception("Scheduled re-score failed")

    sched = BackgroundScheduler(daemon=True)
    sched.add_job(_job, "interval", minutes=interval_minutes, id="hourly_rescore", replace_existing=True)
    sched.start()
    _scheduler = sched
    return sched


def stop_rescore_scheduler() -> None:
    """Gracefully stop background scheduler."""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        _scheduler = None
