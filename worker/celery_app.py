from __future__ import annotations

from backend.app.settings import get_settings

try:
    from celery import Celery  # type: ignore
except ImportError:
    Celery = None

settings = get_settings()
if Celery is None:
    celery_app = None
else:
    celery_app = Celery("neuroconsensus", broker=settings.redis_url, backend=settings.redis_url)
    celery_app.conf.update(
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_soft_time_limit=60 * 60 * 4,
        task_time_limit=60 * 60 * 5,
    )
