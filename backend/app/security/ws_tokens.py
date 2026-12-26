from __future__ import annotations

import hashlib
import hmac
import time


def issue_job_stream_token(secret: str, *, job_id: str, workspace_id: str, ttl_seconds: int = 120) -> str:
    exp = int(time.time()) + ttl_seconds
    payload = f"{job_id}:{workspace_id}:{exp}"
    sig = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{workspace_id}.{sig}"


def verify_job_stream_token(secret: str, token: str, *, job_id: str) -> str | None:
    try:
        exp_text, workspace_id, supplied = token.split(".", 2)
        exp = int(exp_text)
    except (ValueError, AttributeError):
        return None
    if exp < int(time.time()):
        return None
    payload = f"{job_id}:{workspace_id}:{exp}"
    expected = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return workspace_id if hmac.compare_digest(expected, supplied) else None
