"""
AutoBI Engine — Retrain Scheduler
Sets up APScheduler to trigger weekly retraining from feedback data.
Can be run as a standalone process or integrated into the FastAPI app.
"""

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from services.self_learning import scheduled_retrain_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("autobi.scheduler")


def start_scheduler():
    """
    Start the blocking scheduler that runs the retrain job weekly.
    Default: every Sunday at 02:00 UTC.
    """
    scheduler = BlockingScheduler()

    scheduler.add_job(
        scheduled_retrain_job,
        trigger=CronTrigger(day_of_week="sun", hour=2, minute=0),
        id="weekly_retrain",
        name="Weekly ML Retrain from Feedback",
        replace_existing=True,
    )

    logger.info("Scheduler started. Retrain job scheduled for every Sunday 02:00 UTC.")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    start_scheduler()
