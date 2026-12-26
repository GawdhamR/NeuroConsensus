from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from collections import defaultdict
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from backend.app.api.routes import router
from backend.app.api.r1_routes import router as r1_router
from backend.app.database.session import init_db
from backend.app.observability.logging import configure_logging, get_logger
from backend.app.settings import get_settings

settings = get_settings()
configure_logging()
log = get_logger("api")
REQUESTS = Counter(
    "neuroconsensus_http_requests_total", "HTTP requests", ["method", "path", "status"]
)
LATENCY = Histogram(
    "neuroconsensus_http_request_seconds", "HTTP request latency", ["method", "path"]
)


class RequestGuardMiddleware(BaseHTTPMiddleware):
    _local_counts: dict[tuple[str, int], int] = defaultdict(int)
    _lock = Lock()

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                declared = int(content_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"error": {"code": "INVALID_CONTENT_LENGTH"}})
            is_upload = request.url.path.startswith("/api/v1/uploads/") and request.url.path.endswith("/content")
            # Multipart uploads include boundary/header overhead beyond the raw file size.
            limit = (settings.max_upload_bytes + settings.max_api_body_bytes) if is_upload else settings.max_api_body_bytes
            if declared > limit:
                return JSONResponse(status_code=413, content={"error": {"code": "REQUEST_BODY_TOO_LARGE"}})

        if request.url.path.startswith("/api/"):
            identity = request.client.host if request.client else "unknown"
            minute = int(time.time() // 60)
            allowed = True
            if settings.job_execution_mode == "celery":
                try:
                    import redis

                    client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1, socket_timeout=1)
                    key = f"nc:rate:{identity}:{minute}"
                    count = int(client.incr(key))
                    if count == 1:
                        client.expire(key, 120)
                    allowed = count <= settings.rate_limit_per_minute
                except Exception:
                    if settings.environment == "production":
                        return JSONResponse(status_code=503, content={"error": {"code": "RATE_LIMIT_BACKEND_UNAVAILABLE"}})
            else:
                with self._lock:
                    stale = [k for k in self._local_counts if k[1] < minute - 1]
                    for key in stale:
                        self._local_counts.pop(key, None)
                    key = (identity, minute)
                    self._local_counts[key] += 1
                    allowed = self._local_counts[key] <= settings.rate_limit_per_minute
            if not allowed:
                return JSONResponse(status_code=429, content={"error": {"code": "RATE_LIMIT_EXCEEDED"}}, headers={"Retry-After": "60"})
        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        correlation_id = request.headers.get("x-correlation-id") or str(uuid.uuid4())
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            log.exception(
                "request.failed",
                correlation_id=correlation_id,
                error_code=exc.__class__.__name__,
            )
            return JSONResponse(
                status_code=500,
                content={"error": {"code": "INTERNAL_ERROR", "correlation_id": correlation_id}},
            )
        duration = time.perf_counter() - start
        response.headers["X-Correlation-ID"] = correlation_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        if settings.environment == "production":
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        REQUESTS.labels(request.method, request.url.path, response.status_code).inc()
        LATENCY.labels(request.method, request.url.path).observe(duration)
        log.info(
            "request.complete",
            correlation_id=correlation_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration=duration,
        )
        return response


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.database_auto_create:
        init_db()
    yield


app = FastAPI(
    title="NeuroConsensus API",
    version="1.1.3",
    docs_url="/api/docs" if settings.environment != "production" else None,
    redoc_url=None,
    lifespan=lifespan,
)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestGuardMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Idempotency-Key",
        "X-Workspace-ID",
        "X-Dev-Subject",
        "X-Dev-Role",
        "X-Correlation-ID",
    ],
)
app.include_router(router)
app.include_router(r1_router)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
