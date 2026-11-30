"""RQ worker entry point.

Uses SimpleWorker (no fork per job) so that loaded models stay in memory between jobs.
Usage: python worker.py default        (pre-annotation + active-learning scoring)
       python worker.py training       (model fine-tuning)
"""
import logging
import sys

from redis import Redis
from rq import Queue
from rq.worker import SimpleWorker

from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

if __name__ == "__main__":
    queues = sys.argv[1:] or ["default"]
    conn = Redis.from_url(get_settings().redis_url)
    SimpleWorker([Queue(q, connection=conn) for q in queues], connection=conn).work(with_scheduler=False)
