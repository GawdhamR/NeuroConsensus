from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.app.database.models import AuditEvent

SENSITIVE_KEYS = {"authorization", "access_token", "refresh_token", "signed_url", "waveform", "patient_identifier"}


def _scrub(value):
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k.lower() in SENSITIVE_KEYS else _scrub(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def record_event(db: Session, *, workspace_id: str | None, user_subject: str | None, event_name: str, target_type: str | None = None, target_id: str | None = None, details: dict | None = None) -> None:
    db.add(AuditEvent(workspace_id=workspace_id, user_subject=user_subject, event_name=event_name, target_type=target_type, target_id=target_id, details_json=_scrub(details or {}), created_at=datetime.now(timezone.utc)))
    db.commit()
