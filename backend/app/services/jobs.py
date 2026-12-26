from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import AuthContext
from backend.app.database.models import Job


def create_job(db: Session, ctx: AuthContext, job_type: str, idempotency_key: str, input_json: dict) -> Job:
    existing = db.scalar(select(Job).where(Job.workspace_id == ctx.workspace_id, Job.idempotency_key == idempotency_key))
    if existing:
        return existing
    job = Job(workspace_id=ctx.workspace_id, user_subject=ctx.subject, job_type=job_type, idempotency_key=idempotency_key, input_json=input_json, state="queued", progress=0.0, stage="queued")
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def update_job(db: Session, job: Job, *, state: str | None = None, progress: float | None = None, stage: str | None = None, result_json: dict | None = None, error_code: str | None = None, error_message: str | None = None) -> Job:
    if state is not None:
        job.state = state
    if progress is not None:
        job.progress = max(0.0, min(1.0, progress))
    if stage is not None:
        job.stage = stage
    if result_json is not None:
        job.result_json = result_json
    job.error_code = error_code
    job.error_message = error_message
    db.commit()
    db.refresh(job)
    return job
