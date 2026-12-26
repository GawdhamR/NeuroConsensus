from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
import math
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import AuthContext, Role, get_auth_context, require_role
from backend.app.database.models import (
    Artifact,
    Channel,
    Dataset,
    DatasetVersion,
    Job,
    ModelVersion,
    Patient,
    Prediction,
    Report,
    UncertaintyComponent,
    ReviewDisposition,
    Seizure,
    Upload,
)
from backend.app.database.session import get_db
from backend.app.schemas.api import (
    DatasetCreate,
    JobRequest,
    ModelTrainRequest,
    PennsieveImportRequest,
    PredictionRequest,
    ReportGenerateRequest,
    ReviewRequest,
    UploadComplete,
    UploadInitiate,
)
from backend.app.services.audit import record_event
from backend.app.services.jobs import create_job
from backend.app.services.deletion import purge_dataset_derived_data
from backend.app.services.waveforms import WaveformRangeError, bounded_waveform, spectra_from_waveform
from backend.app.settings import Settings, get_settings
from backend.app.security.uploads import scan_upload_file, validate_upload_declaration
from backend.app.security.ws_tokens import issue_job_stream_token, verify_job_stream_token
from backend.app.storage.base import LocalStorage, make_storage
from neuroconsensus import __version__
from neuroconsensus.evaluation.metrics import ndcg_at_k
from neuroconsensus.evaluation.risk_coverage import risk_coverage
from worker.tasks.jobs import run_job_inline

router = APIRouter()


def _dataset_or_404(db: Session, workspace_id: str, dataset_id: str) -> Dataset:
    ds = db.scalar(
        select(Dataset).where(
            Dataset.id == dataset_id,
            Dataset.workspace_id == workspace_id,
            Dataset.deleted_at.is_(None),
        )
    )
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    return ds


def _run_or_enqueue(job: Job, settings: Settings) -> None:
    if settings.job_execution_mode == "inline":
        try:
            run_job_inline(job.id)
        except Exception:
            # The worker persists a durable failure record. API job creation remains a 202
            # rather than converting an expected scientific/provider failure into an HTTP 500.
            return
    else:
        from worker.tasks.jobs import execute_job

        execute_job.delay(job.id)


@router.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
def readyz(
    db: Session = Depends(get_db), settings: Settings = Depends(get_settings)
) -> JSONResponse:
    checks: dict[str, dict] = {}
    try:
        db.execute(text("SELECT 1"))
        schema_ok = inspect(db.get_bind()).has_table("datasets")
        checks["database"] = {"ok": schema_ok, "schema": "present" if schema_ok else "missing"}
    except Exception as exc:
        checks["database"] = {"ok": False, "error": exc.__class__.__name__}
    try:
        storage = make_storage(settings)
        if isinstance(storage, LocalStorage):
            storage.root.mkdir(parents=True, exist_ok=True)
            checks["object_storage"] = {"ok": storage.root.exists()}
        else:
            checks["object_storage"] = {"ok": bool(settings.s3_bucket)}
    except Exception as exc:
        checks["object_storage"] = {"ok": False, "error": exc.__class__.__name__}
    if settings.job_execution_mode == "inline":
        checks["broker"] = {"ok": True, "mode": "inline"}
        checks["worker"] = {"ok": True, "mode": "inline"}
    else:
        try:
            import redis

            client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1, socket_timeout=1)
            checks["broker"] = {"ok": bool(client.ping()), "mode": "celery"}
        except Exception as exc:
            checks["broker"] = {"ok": False, "mode": "celery", "error": exc.__class__.__name__}
        try:
            from worker.celery_app import celery_app

            if celery_app is None:
                raise RuntimeError("Celery unavailable")
            replies = celery_app.control.ping(timeout=1.0)
            checks["worker"] = {"ok": bool(replies), "responding_workers": len(replies or [])}
        except Exception as exc:
            checks["worker"] = {"ok": False, "error": exc.__class__.__name__}
    ok = all(x.get("ok") for x in checks.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not_ready", "checks": checks},
    )


@router.get("/api/v1/version")
def version(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "api": "v1",
        "package_version": __version__,
        "build_id": settings.build_id,
        "clinical_use": False,
    }


@router.post("/api/v1/datasets", status_code=201)
def create_dataset(
    body: DatasetCreate,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
) -> dict:
    if not body.deidentified_attested:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "PHI_PROHIBITED",
                "message": "Deidentified research data attestation is required.",
            },
        )
    ds = Dataset(
        workspace_id=ctx.workspace_id,
        name=body.name,
        source_type=body.source_type,
        deidentified_attested=True,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    record_event(
        db,
        workspace_id=ctx.workspace_id,
        user_subject=ctx.subject,
        event_name="dataset.created",
        target_type="dataset",
        target_id=ds.id,
    )
    return {"id": ds.id, "name": ds.name, "status": ds.status, "source_type": ds.source_type}


@router.get("/api/v1/datasets")
def list_datasets(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    q = (
        select(Dataset)
        .where(Dataset.workspace_id == ctx.workspace_id, Dataset.deleted_at.is_(None))
        .order_by(Dataset.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    items = db.scalars(q).all()
    total = (
        db.scalar(
            select(func.count())
            .select_from(Dataset)
            .where(Dataset.workspace_id == ctx.workspace_id, Dataset.deleted_at.is_(None))
        )
        or 0
    )
    return {
        "items": [
            {"id": d.id, "name": d.name, "status": d.status, "source_type": d.source_type}
            for d in items
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/api/v1/datasets/{dataset_id}")
def get_dataset(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    d = _dataset_or_404(db, ctx.workspace_id, dataset_id)
    return {
        "id": d.id,
        "name": d.name,
        "status": d.status,
        "source_type": d.source_type,
        "current_version_id": d.current_version_id,
    }


@router.get("/api/v1/datasets/{dataset_id}/patients")
def dataset_patients(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, dataset_id)
    rows = db.scalars(
        select(Patient).where(Patient.dataset_id == dataset_id, Patient.workspace_id == ctx.workspace_id)
        .order_by(Patient.research_id)
    ).all()
    return {"items": [{"id": p.id, "research_id": p.research_id} for p in rows]}


@router.delete("/api/v1/datasets/{dataset_id}", status_code=204)
def delete_dataset(
    dataset_id: str,
    ctx: AuthContext = Depends(require_role(Role.ADMIN)),
    db: Session = Depends(get_db),
) -> Response:
    from datetime import datetime, timezone

    d = _dataset_or_404(db, ctx.workspace_id, dataset_id)
    purge = purge_dataset_derived_data(
        db, make_storage(get_settings()), workspace_id=ctx.workspace_id, dataset_id=dataset_id
    )
    d.deleted_at = datetime.now(timezone.utc)
    d.status = "deleted"
    d.current_version_id = None
    db.commit()
    record_event(
        db,
        workspace_id=ctx.workspace_id,
        user_subject=ctx.subject,
        event_name="dataset.deleted",
        target_type="dataset",
        target_id=d.id,
        details={"managed_data_purged": True, **purge},
    )
    return Response(status_code=204)


@router.post("/api/v1/uploads/initiate", status_code=201)
def initiate_upload(
    body: UploadInitiate,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, body.dataset_id)
    if body.size_bytes > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail={"code": "UPLOAD_TOO_LARGE"})
    try:
        normalized_filename = validate_upload_declaration(body.filename, body.content_type)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail={"code": "UNSUPPORTED_UPLOAD", "message": str(exc)}) from exc
    used = db.scalar(
        select(func.coalesce(func.sum(Upload.expected_size), 0)).where(
            Upload.workspace_id == ctx.workspace_id, Upload.state.in_(["initiated", "uploaded", "completed"])
        )
    ) or 0
    if int(used) + body.size_bytes > settings.workspace_storage_quota_bytes:
        raise HTTPException(status_code=413, detail={"code": "WORKSPACE_STORAGE_QUOTA_EXCEEDED"})
    upload_id = str(uuid4())
    key = (
        f"workspaces/{ctx.workspace_id}/datasets/{body.dataset_id}/uploads/"
        f"{upload_id}/{normalized_filename}"
    )
    up = Upload(
        id=upload_id,
        workspace_id=ctx.workspace_id,
        dataset_id=body.dataset_id,
        filename=normalized_filename,
        content_type=body.content_type,
        expected_size=body.size_bytes,
        storage_key=key,
    )
    db.add(up)
    db.commit()
    return {
        "upload_id": up.id,
        "method": "PUT_API",
        "upload_path": f"/api/v1/uploads/{up.id}/content",
        "max_bytes": settings.max_upload_bytes,
    }


@router.put("/api/v1/uploads/{upload_id}/content")
async def upload_content(
    upload_id: str,
    file: UploadFile = File(...),
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    up = db.scalar(
        select(Upload).where(Upload.id == upload_id, Upload.workspace_id == ctx.workspace_id)
    )
    if not up:
        raise HTTPException(status_code=404, detail={"code": "UPLOAD_NOT_FOUND"})
    # Stream multipart content to an isolated temporary file. Multi-gigabyte BIDS archives
    # must never be buffered in API memory.
    with tempfile.NamedTemporaryFile(prefix="nc-upload-", suffix=".zip", delete=False) as tf:
        temp_path = Path(tf.name)
        size = 0
        first = b""
        try:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                if not first:
                    first = chunk[:4]
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(status_code=413, detail={"code": "UPLOAD_TOO_LARGE"})
                tf.write(chunk)
        finally:
            await file.close()
    try:
        if size != up.expected_size:
            raise HTTPException(status_code=422, detail={"code": "UPLOAD_SIZE_MISMATCH"})
        if not first.startswith(b"PK"):
            raise HTTPException(status_code=415, detail={"code": "MIME_MAGIC_MISMATCH"})
        try:
            up.malware_scan_status = scan_upload_file(temp_path, settings)
        except ValueError as exc:
            up.malware_scan_status = "rejected"; up.state = "rejected"; db.commit()
            raise HTTPException(status_code=422, detail={"code": "MALWARE_SCAN_REJECTED"}) from exc
        sha, stored_size = make_storage(settings).put_file(up.storage_key, temp_path)
        up.sha256 = sha
        up.state = "uploaded"
        db.commit()
        return {"upload_id": up.id, "sha256": sha, "size_bytes": stored_size}
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/api/v1/uploads/{upload_id}/complete")
def complete_upload(
    upload_id: str,
    body: UploadComplete,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    up = db.scalar(
        select(Upload).where(Upload.id == upload_id, Upload.workspace_id == ctx.workspace_id)
    )
    if not up:
        raise HTTPException(status_code=404, detail={"code": "UPLOAD_NOT_FOUND"})
    if up.state != "uploaded" or up.sha256 != body.sha256:
        raise HTTPException(
            status_code=409, detail={"code": "UPLOAD_NOT_READY_OR_CHECKSUM_MISMATCH"}
        )
    if Path(up.filename).suffix.lower() != ".zip":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "BIDS_ARCHIVE_REQUIRED",
                "message": "Standalone recordings must be packaged with their BIDS sidecars.",
            },
        )
    from neuroconsensus.io.safe_archive import inspect_zip

    storage = make_storage(settings)
    with tempfile.NamedTemporaryFile(suffix=".zip") as tf:
        storage.get_file(up.storage_key, Path(tf.name))
        inspect_zip(tf.name)
    version = DatasetVersion(
        workspace_id=ctx.workspace_id,
        dataset_id=up.dataset_id,
        fingerprint_sha256=up.sha256,
        storage_key=up.storage_key,
        metadata_json={"filename": up.filename},
    )
    db.add(version)
    db.flush()
    ds = _dataset_or_404(db, ctx.workspace_id, up.dataset_id)
    ds.current_version_id = version.id
    ds.status = "uploaded"
    up.state = "completed"
    db.commit()
    return {
        "dataset_id": ds.id,
        "dataset_version_id": version.id,
        "fingerprint_sha256": version.fingerprint_sha256,
    }


@router.post("/api/v1/datasets/{dataset_id}/imports/pennsieve", status_code=202)
def start_pennsieve_import(
    dataset_id: str,
    body: PennsieveImportRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    ds = _dataset_or_404(db, ctx.workspace_id, dataset_id)
    if ds.source_type != "pennsieve":
        raise HTTPException(status_code=409, detail={"code": "DATASET_SOURCE_TYPE_MISMATCH"})
    if not body.license_attested:
        raise HTTPException(
            status_code=422,
            detail={"code": "LICENSE_ATTESTATION_REQUIRED", "message": "Confirm the dataset license permits this research import."},
        )
    job = create_job(
        db, ctx, "pennsieve_import", body.idempotency_key,
        {
            "dataset_id": dataset_id,
            "discover_dataset_id": body.discover_dataset_id,
            "version_id": body.version_id,
            "license_attested": True,
        },
    )
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state, "progress": job.progress}


@router.post("/api/v1/datasets/{dataset_id}/audit", status_code=202)
def start_audit(
    dataset_id: str,
    body: JobRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, dataset_id)
    job = create_job(db, ctx, "dataset_audit", body.idempotency_key, {"dataset_id": dataset_id})
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state, "progress": job.progress}


@router.post("/api/v1/datasets/{dataset_id}/features/extract", status_code=202)
def start_features(
    dataset_id: str,
    body: JobRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, dataset_id)
    job = create_job(
        db, ctx, "feature_extract", body.idempotency_key, {"dataset_id": dataset_id}
    )
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state, "progress": job.progress}


@router.post("/api/v1/models/train", status_code=202)
def train_model(
    body: ModelTrainRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, body.dataset_id)
    job = create_job(db, ctx, "model_train", body.idempotency_key, body.model_dump())
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state}


@router.get("/api/v1/models")
def list_models(
    ctx: AuthContext = Depends(get_auth_context), db: Session = Depends(get_db)
) -> dict:
    models = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.workspace_id == ctx.workspace_id)
        .order_by(ModelVersion.created_at.desc())
    ).all()
    return {
        "items": [
            {
                "id": m.id,
                "name": m.name,
                "target": m.target,
                "algorithm": m.algorithm,
                "validated": m.validated,
            }
            for m in models
        ]
    }


@router.get("/api/v1/models/{model_id}")
def get_model(
    model_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    m = db.scalar(
        select(ModelVersion).where(
            ModelVersion.id == model_id, ModelVersion.workspace_id == ctx.workspace_id
        )
    )
    if not m:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND"})
    return {
        "id": m.id,
        "name": m.name,
        "target": m.target,
        "algorithm": m.algorithm,
        "validated": m.validated,
        "metrics": m.metrics_json,
        "feature_schema_hash": m.feature_schema_hash,
        "preprocessing_version": m.preprocessing_version,
    }


@router.post("/api/v1/consensus/predict", status_code=202)
def predict(
    body: PredictionRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    _dataset_or_404(db, ctx.workspace_id, body.dataset_id)
    model = db.scalar(
        select(ModelVersion).where(
            ModelVersion.id == body.model_id, ModelVersion.workspace_id == ctx.workspace_id
        )
    )
    if not model or not model.validated:
        raise HTTPException(status_code=409, detail={"code": "MISSING_VALIDATED_MODEL"})
    if (
        model.feature_schema_hash != body.feature_schema_hash
        or model.preprocessing_version != body.preprocessing_version
    ):
        raise HTTPException(status_code=409, detail={"code": "MODEL_INPUT_INCOMPATIBLE"})
    job = create_job(db, ctx, "prediction", body.idempotency_key, body.model_dump())
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state}


@router.get("/api/v1/predictions/{prediction_id}")
def get_prediction(
    prediction_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    p = db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.workspace_id == ctx.workspace_id
        )
    )
    if not p:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    return {
        "id": p.id,
        "model_id": p.model_id,
        "dataset_id": p.dataset_id,
        "output": p.output_json,
        "abstained": p.abstained,
        "abstention_reasons": p.abstention_reasons,
    }


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@router.get("/api/v1/predictions/{prediction_id}/reliability")
def prediction_reliability(
    prediction_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    """Return numerical reliability/selective-prediction data for frontend rendering."""
    prediction = db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.workspace_id == ctx.workspace_id
        )
    )
    if not prediction:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    model = db.scalar(
        select(ModelVersion).where(
            ModelVersion.id == prediction.model_id, ModelVersion.workspace_id == ctx.workspace_id
        )
    )
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND"})
    target = str(prediction.output_json.get("target", model.target))
    rows = list(prediction.output_json.get("rows", []))
    prob_key = f"{target}_consensus_probability"
    vote_key = f"{target}_votes"
    n_key = f"n_{target}_annotators"

    labeled = [
        row for row in rows
        if row.get(vote_key) is not None and int(row.get(n_key, 0) or 0) > 0
        and row.get(prob_key) is not None
    ]
    calibration: list[dict] = []
    if labeled:
        edges = np.linspace(0.0, 1.0, 11)
        for i in range(10):
            selected = [
                row for row in labeled
                if float(row[prob_key]) >= edges[i]
                and (float(row[prob_key]) <= edges[i + 1] if i == 9 else float(row[prob_key]) < edges[i + 1])
            ]
            if not selected:
                continue
            decisions = sum(int(row[n_key]) for row in selected)
            calibration.append({
                "bin_low": float(edges[i]),
                "bin_high": float(edges[i + 1]),
                "mean_predicted_probability": float(
                    sum(float(row[prob_key]) * int(row[n_key]) for row in selected) / decisions
                ),
                "observed_expert_positive_rate": float(
                    sum(int(row[vote_key]) for row in selected) / decisions
                ),
                "expert_decisions": decisions,
                "contacts": len(selected),
            })

    patient_performance: list[dict] = []
    by_patient: dict[str, list[dict]] = defaultdict(list)
    for row in labeled:
        by_patient[str(row.get("patient_id", "unknown"))].append(row)
    for patient_id, group in sorted(by_patient.items()):
        decisions = sum(int(row[n_key]) for row in group)
        error = sum(
            int(row[vote_key]) * (1.0 - float(row[prob_key])) ** 2
            + (int(row[n_key]) - int(row[vote_key])) * float(row[prob_key]) ** 2
            for row in group
        )
        patient_performance.append({
            "patient_id": patient_id,
            "expert_brier": float(error / decisions),
            "expert_decisions": decisions,
            "contacts": len(group),
        })

    # Risk is seizure-level NDCG@5 loss, preserving the case-level abstention protocol.
    case_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in labeled:
        case_rows[(str(row.get("patient_id")), str(row.get("seizure_id")))].append(row)
    case_losses: list[float] = []
    uncertainty_vectors: dict[str, list[float]] = defaultdict(list)
    uncertainty_names = (
        "epistemic_uncertainty",
        "predicted_clinical_ambiguity",
        "ood_score",
        "methodological_instability",
    )
    for group in case_rows.values():
        pvals = np.asarray([float(row[prob_key]) for row in group], dtype=float)
        rel = np.asarray([int(row[vote_key]) / int(row[n_key]) for row in group], dtype=float)
        case_losses.append(1.0 - ndcg_at_k(rel, pvals, min(5, len(group))))
        order = np.lexsort((np.arange(len(pvals)), -pvals))[: min(5, len(group))]
        for name in uncertainty_names:
            vals = [group[i].get(name) for i in order]
            finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            uncertainty_vectors[name].append(float(np.mean(finite)) if finite else float("nan"))
        qualities = [group[i].get("signal_quality") for i in order]
        qfinite = [float(v) for v in qualities if v is not None and math.isfinite(float(v))]
        uncertainty_vectors["signal_quality_uncertainty"].append(
            1.0 - float(np.mean(qfinite)) if qfinite else float("nan")
        )
    risk_curves: dict[str, list[dict]] = {}
    if case_losses:
        losses = np.asarray(case_losses, dtype=float)
        coverages = tuple(float(x) for x in np.linspace(1.0, 0.5, 6))
        for name, values in uncertainty_vectors.items():
            u = np.asarray(values, dtype=float)
            valid = np.isfinite(losses) & np.isfinite(u)
            if valid.sum() >= 2:
                risk_curves[name] = risk_coverage(losses[valid], u[valid], coverages=coverages)

    reason_counts = Counter(
        reason for row in rows for reason in (row.get("abstention_reasons") or [])
    )
    ood_values = [float(row["ood_score"]) for row in rows if row.get("ood_score") is not None]
    instability_values = [
        float(row["methodological_instability"])
        for row in rows if row.get("methodological_instability") is not None
    ]
    return {
        "prediction_id": prediction.id,
        "target": target,
        "calibration_curve": calibration,
        "risk_coverage": risk_curves,
        "patient_performance": patient_performance,
        "model_metrics": model.metrics_json,
        "expert_disagreement_association": _finite_or_none(
            model.metrics_json.get("predicted_vs_observed_ambiguity_spearman")
        ),
        "ood": {
            "mean_score": _finite_or_none(float(np.mean(ood_values))) if ood_values else None,
            "max_score": _finite_or_none(float(np.max(ood_values))) if ood_values else None,
            "flagged_contacts": sum(bool(row.get("ood")) for row in rows),
        },
        "preprocessing_sensitivity": {
            "available": bool(instability_values),
            "mean_instability": _finite_or_none(float(np.mean(instability_values))) if instability_values else None,
            "max_instability": _finite_or_none(float(np.max(instability_values))) if instability_values else None,
        },
        "abstention": {
            "contacts": len(rows),
            "abstained_contacts": sum(bool(row.get("abstained")) for row in rows),
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "limitations": [] if labeled else [
            "Reliability curves are unavailable because this prediction has no expert labels."
        ],
    }


@router.get("/api/v1/datasets/{dataset_id}/cross-seizure-consensus")
def dataset_cross_seizure_consensus(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    """Aggregate latest persisted onset/spread predictions by bipolar contact identifier."""
    _dataset_or_404(db, ctx.workspace_id, dataset_id)
    predictions = db.scalars(
        select(Prediction).where(
            Prediction.workspace_id == ctx.workspace_id,
            Prediction.dataset_id == dataset_id,
        ).order_by(Prediction.created_at.desc())
    ).all()
    latest: dict[str, Prediction] = {}
    model_cache: dict[str, ModelVersion] = {}
    for prediction in predictions:
        model = model_cache.get(prediction.model_id)
        if model is None:
            model = db.scalar(select(ModelVersion).where(
                ModelVersion.id == prediction.model_id,
                ModelVersion.workspace_id == ctx.workspace_id,
            ))
            if model:
                model_cache[prediction.model_id] = model
        if model and model.target in {"onset", "spread"} and model.target not in latest:
            latest[model.target] = prediction
    if not latest:
        return {"items": [], "prediction_sources": {}, "message": "No persisted onset/spread predictions are available."}

    joined: dict[tuple[str, str, str], dict] = {}
    for target, prediction in latest.items():
        pkey = f"{target}_consensus_probability"
        vkey = f"{target}_expert_vote_proportion"
        for row in prediction.output_json.get("rows", []):
            key = (str(row.get("patient_id")), str(row.get("seizure_id")), str(row.get("electrode_id")))
            rec = joined.setdefault(key, {
                "patient_id": key[0], "seizure_id": key[1], "electrode_id": key[2],
                "seizure_type": row.get("seizure_type", "unknown"),
                "methodological_instability": [],
            })
            rec[f"{target}_probability"] = row.get(pkey)
            rec[f"{target}_expert_vote_proportion"] = row.get(vkey)
            if row.get("methodological_instability") is not None:
                rec["methodological_instability"].append(float(row["methodological_instability"]))

    reviews = db.scalars(
        select(ReviewDisposition).where(
            ReviewDisposition.workspace_id == ctx.workspace_id,
            ReviewDisposition.prediction_id.in_([p.id for p in latest.values()]),
        ).order_by(ReviewDisposition.created_at)
    ).all()
    reviews_by_contact: dict[str, list[ReviewDisposition]] = defaultdict(list)
    for review in reviews:
        if review.electrode_id:
            reviews_by_contact[review.electrode_id].append(review)

    by_contact: dict[str, list[dict]] = defaultdict(list)
    for rec in joined.values():
        by_contact[rec["electrode_id"]].append(rec)
    items: list[dict] = []
    for contact, group in by_contact.items():
        onset = [float(x["onset_probability"]) for x in group if x.get("onset_probability") is not None]
        spread = [float(x["spread_probability"]) for x in group if x.get("spread_probability") is not None]
        inst = [v for x in group for v in x.get("methodological_instability", [])]
        type_groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"onset": [], "spread": []})
        for row in group:
            typ = str(row.get("seizure_type") or "unknown")
            if row.get("onset_probability") is not None:
                type_groups[typ]["onset"].append(float(row["onset_probability"]))
            if row.get("spread_probability") is not None:
                type_groups[typ]["spread"].append(float(row["spread_probability"]))
        stratified = {
            typ: {
                "seizures": sum(1 for x in group if str(x.get("seizure_type") or "unknown") == typ),
                "mean_onset_probability": _finite_or_none(float(np.mean(vals["onset"]))) if vals["onset"] else None,
                "mean_spread_probability": _finite_or_none(float(np.mean(vals["spread"]))) if vals["spread"] else None,
            }
            for typ, vals in sorted(type_groups.items())
        }
        contact_reviews = reviews_by_contact.get(contact, [])
        items.append({
            "contact": contact,
            "seizures_observed": len({(x["patient_id"], x["seizure_id"]) for x in group}),
            "high_rank_recurrence": float(np.mean(np.asarray(onset) >= 0.5)) if onset else None,
            "mean_onset_probability": _finite_or_none(float(np.mean(onset))) if onset else None,
            "mean_spread_probability": _finite_or_none(float(np.mean(spread))) if spread else None,
            "onset_variability": _finite_or_none(float(np.std(onset, ddof=1))) if len(onset) > 1 else (0.0 if onset else None),
            "spread_variability": _finite_or_none(float(np.std(spread, ddof=1))) if len(spread) > 1 else (0.0 if spread else None),
            "mean_methodological_instability": _finite_or_none(float(np.mean(inst))) if inst else None,
            "seizure_type_summary": stratified,
            "reviewer_dispositions": dict(Counter(r.disposition for r in contact_reviews)),
            "latest_reviewer_disposition": contact_reviews[-1].disposition if contact_reviews else None,
        })
    items.sort(key=lambda x: (-(x["mean_onset_probability"] if x["mean_onset_probability"] is not None else -1.0), x["contact"]))
    return {
        "items": items,
        "prediction_sources": {target: prediction.id for target, prediction in latest.items()},
    }


@router.get("/api/v1/patients/{patient_id}/seizures")
def patient_seizures(
    patient_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.scalars(
        select(Seizure).where(
            Seizure.patient_id == patient_id, Seizure.workspace_id == ctx.workspace_id
        )
    ).all()
    return {
        "items": [
            {
                "id": s.id,
                "research_id": s.research_id,
                "seizure_type": s.seizure_type,
                "onset_s": s.onset_s,
                "spread_s": s.spread_s,
            }
            for s in rows
        ]
    }


def _seizure_or_404(db: Session, workspace_id: str, seizure_id: str) -> Seizure:
    row = db.scalar(
        select(Seizure).where(
            Seizure.id == seizure_id, Seizure.workspace_id == workspace_id
        )
    )
    if not row:
        raise HTTPException(status_code=404, detail={"code": "SEIZURE_NOT_FOUND"})
    return row


@router.get("/api/v1/seizures/{seizure_id}/waveforms")
def waveform(
    seizure_id: str,
    start_s: float | None = Query(None, ge=0),
    duration_s: float = Query(10, gt=0, le=30),
    channels: str = Query(""),
    montage: str = Query("bipolar", pattern="^(bipolar|car|referential)$"),
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    seizure = _seizure_or_404(db, ctx.workspace_id, seizure_id)
    if not seizure.waveform_artifact_id:
        raise HTTPException(status_code=404, detail={"code": "NO_WAVEFORM_ARTIFACT"})
    artifact = db.scalar(
        select(Artifact).where(
            Artifact.id == seizure.waveform_artifact_id, Artifact.workspace_id == ctx.workspace_id
        )
    )
    if not artifact:
        raise HTTPException(status_code=404, detail={"code": "NO_WAVEFORM_ARTIFACT"})
    try:
        return bounded_waveform(
            make_storage(settings), artifact, seizure, start_s=start_s, duration_s=duration_s,
            requested_channels=[x.strip() for x in channels.split(",") if x.strip()], montage=montage,
        )
    except WaveformRangeError as exc:
        raise HTTPException(status_code=416, detail={"code": "WAVEFORM_RANGE_UNAVAILABLE", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_WAVEFORM_REQUEST", "message": str(exc)}) from exc


@router.get("/api/v1/seizures/{seizure_id}/spectra")
def spectra(
    seizure_id: str,
    start_s: float | None = Query(None, ge=0),
    duration_s: float = Query(10, gt=0, le=30),
    channels: str = Query(""),
    montage: str = Query("bipolar", pattern="^(bipolar|car|referential)$"),
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    seizure = _seizure_or_404(db, ctx.workspace_id, seizure_id)
    if not seizure.waveform_artifact_id:
        raise HTTPException(status_code=404, detail={"code": "NO_WAVEFORM_ARTIFACT"})
    artifact = db.scalar(
        select(Artifact).where(
            Artifact.id == seizure.waveform_artifact_id, Artifact.workspace_id == ctx.workspace_id
        )
    )
    if not artifact:
        raise HTTPException(status_code=404, detail={"code": "NO_WAVEFORM_ARTIFACT"})
    try:
        wave = bounded_waveform(
            make_storage(settings), artifact, seizure, start_s=start_s, duration_s=duration_s,
            requested_channels=[x.strip() for x in channels.split(",") if x.strip()], montage=montage,
        )
        return {"seizure_id": seizure.id, "montage": montage, **spectra_from_waveform(wave), "status": "ok"}
    except WaveformRangeError as exc:
        raise HTTPException(status_code=416, detail={"code": "WAVEFORM_RANGE_UNAVAILABLE", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_SPECTRAL_REQUEST", "message": str(exc)}) from exc


@router.get("/api/v1/seizures/{seizure_id}/electrodes")
def electrodes(
    seizure_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    _seizure_or_404(db, ctx.workspace_id, seizure_id)
    rows = db.scalars(
        select(Channel).where(
            Channel.seizure_id == seizure_id, Channel.workspace_id == ctx.workspace_id
        )
    ).all()
    return {
        "items": [
            {
                "id": c.id,
                "name": c.name,
                "status": c.status,
                "x_mm": c.x_mm,
                "y_mm": c.y_mm,
                "z_mm": c.z_mm,
            }
            for c in rows
        ]
    }


@router.get("/api/v1/jobs")
def list_jobs(
    limit: int = Query(50, ge=1, le=200),
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.scalars(
        select(Job).where(Job.workspace_id == ctx.workspace_id).order_by(Job.created_at.desc()).limit(limit)
    ).all()
    return {
        "items": [
            {
                "id": j.id, "type": j.job_type, "state": j.state, "progress": j.progress,
                "stage": j.stage, "error": None if not j.error_code else {"code": j.error_code, "message": j.error_message},
            } for j in rows
        ]
    }


@router.get("/api/v1/jobs/{job_id}")
def get_job(
    job_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    j = db.scalar(
        select(Job).where(Job.id == job_id, Job.workspace_id == ctx.workspace_id)
    )
    if not j:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND"})
    return {
        "id": j.id,
        "type": j.job_type,
        "state": j.state,
        "progress": j.progress,
        "stage": j.stage,
        "result": j.result_json,
        "error": None
        if not j.error_code
        else {"code": j.error_code, "message": j.error_message},
    }


@router.post("/api/v1/jobs/{job_id}/stream-token")
def job_stream_token(
    job_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    j = db.scalar(select(Job).where(Job.id == job_id, Job.workspace_id == ctx.workspace_id))
    if not j:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND"})
    token = issue_job_stream_token(settings.artifact_signing_secret, job_id=job_id, workspace_id=ctx.workspace_id)
    return {"token": token, "expires_in": 120}


@router.post("/api/v1/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
) -> dict:
    j = db.scalar(
        select(Job).where(Job.id == job_id, Job.workspace_id == ctx.workspace_id)
    )
    if not j:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND"})
    if j.state in {"succeeded", "failed", "cancelled"}:
        return {"id": j.id, "state": j.state}
    j.cancel_requested = True
    db.commit()
    return {"id": j.id, "state": j.state, "cancel_requested": True}


@router.websocket("/api/v1/jobs/{job_id}/stream")
async def job_stream(websocket: WebSocket, job_id: str) -> None:
    settings = get_settings()
    token = websocket.query_params.get("stream_token", "")
    workspace_id = verify_job_stream_token(settings.artifact_signing_secret, token, job_id=job_id)
    if not workspace_id:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    try:
        for _ in range(120):
            from backend.app.database.session import SessionLocal

            with SessionLocal() as db:
                j = db.scalar(select(Job).where(Job.id == job_id, Job.workspace_id == workspace_id))
                if not j:
                    await websocket.send_json({"error": {"code": "JOB_NOT_FOUND"}})
                    return
                await websocket.send_json(
                    {"id": j.id, "state": j.state, "progress": j.progress, "stage": j.stage}
                )
                if j.state in {"succeeded", "failed", "cancelled"}:
                    return
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        return


@router.get("/api/v1/predictions/{prediction_id}/uncertainty")
def prediction_uncertainty(
    prediction_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    p = db.scalar(select(Prediction).where(Prediction.id == prediction_id, Prediction.workspace_id == ctx.workspace_id))
    if not p:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    rows = db.scalars(
        select(UncertaintyComponent).where(
            UncertaintyComponent.prediction_id == prediction_id,
            UncertaintyComponent.workspace_id == ctx.workspace_id,
        )
    ).all()
    return {"items": [{"type": r.component_type, "value": r.value, "details": r.details_json} for r in rows]}


@router.get("/api/v1/predictions/{prediction_id}/reviews")
def prediction_reviews(
    prediction_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    p = db.scalar(select(Prediction).where(Prediction.id == prediction_id, Prediction.workspace_id == ctx.workspace_id))
    if not p:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    rows = db.scalars(
        select(ReviewDisposition).where(
            ReviewDisposition.prediction_id == prediction_id,
            ReviewDisposition.workspace_id == ctx.workspace_id,
        ).order_by(ReviewDisposition.created_at)
    ).all()
    return {"items": [{"id": r.id, "reviewer": r.reviewer_subject, "disposition": r.disposition, "rationale": r.rationale, "seizure_id": r.seizure_id, "electrode_id": r.electrode_id, "created_at": r.created_at.isoformat()} for r in rows]}


@router.post("/api/v1/predictions/{prediction_id}/reviews", status_code=201)
def review_prediction(
    prediction_id: str,
    body: ReviewRequest,
    ctx: AuthContext = Depends(require_role(Role.REVIEWER)),
    db: Session = Depends(get_db),
) -> dict:
    p = db.scalar(
        select(Prediction).where(
            Prediction.id == prediction_id, Prediction.workspace_id == ctx.workspace_id
        )
    )
    if not p:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    if (body.seizure_id is None) != (body.electrode_id is None):
        raise HTTPException(status_code=422, detail={"code": "REVIEW_CONTACT_INCOMPLETE"})
    if body.seizure_id is not None:
        valid_contact = any(
            str(row.get("seizure_id")) == body.seizure_id
            and str(row.get("electrode_id")) == body.electrode_id
            for row in p.output_json.get("rows", [])
        )
        if not valid_contact:
            raise HTTPException(status_code=422, detail={"code": "REVIEW_CONTACT_NOT_IN_PREDICTION"})
    review = ReviewDisposition(
        workspace_id=ctx.workspace_id,
        prediction_id=p.id,
        seizure_id=body.seizure_id,
        electrode_id=body.electrode_id,
        reviewer_subject=ctx.subject,
        disposition=body.disposition,
        rationale=body.rationale,
    )
    db.add(review)
    db.commit()
    db.refresh(review)
    record_event(
        db,
        workspace_id=ctx.workspace_id,
        user_subject=ctx.subject,
        event_name="prediction.reviewed",
        target_type="prediction",
        target_id=p.id,
        details={"disposition": body.disposition, "seizure_id": body.seizure_id, "electrode_id": body.electrode_id},
    )
    return {"id": review.id, "prediction_id": p.id, "disposition": review.disposition, "seizure_id": review.seizure_id, "electrode_id": review.electrode_id}


@router.post("/api/v1/reports/generate", status_code=202)
def generate_report(
    body: ReportGenerateRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    prediction = db.scalar(
        select(Prediction).where(Prediction.id == body.prediction_id, Prediction.workspace_id == ctx.workspace_id)
    )
    if not prediction:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND"})
    job = create_job(db, ctx, "report_generation", body.idempotency_key, body.model_dump())
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "state": job.state, "progress": job.progress}


@router.get("/api/v1/reports/{report_id}")
def get_report(
    report_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    r = db.scalar(
        select(Report).where(Report.id == report_id, Report.workspace_id == ctx.workspace_id)
    )
    if not r:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND"})
    return {
        "id": r.id,
        "type": r.report_type,
        "artifact_id": r.artifact_id,
        "metadata": r.metadata_json,
    }


@router.get("/api/v1/artifacts/{artifact_id}/download")
def artifact_download(
    artifact_id: str,
    exp: int | None = None,
    sig: str | None = None,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    a = db.scalar(
        select(Artifact).where(
            Artifact.id == artifact_id, Artifact.workspace_id == ctx.workspace_id
        )
    )
    if not a:
        raise HTTPException(status_code=404, detail={"code": "ARTIFACT_NOT_FOUND"})
    storage = make_storage(settings)
    if isinstance(storage, LocalStorage):
        if exp is None or sig is None:
            token = storage.signed_token(a.id, 300)
            return {
                "download_url": f"/api/v1/artifacts/{a.id}/download?{token}",
                "expires_in": 300,
            }
        if not storage.verify_token(a.id, exp, sig):
            raise HTTPException(
                status_code=403, detail={"code": "SIGNED_URL_EXPIRED_OR_INVALID"}
            )
        return Response(
            content=storage.get_bytes(a.storage_key),
            media_type=a.media_type,
            headers={"Content-Disposition": f'attachment; filename="{a.id}"'},
        )
    return {"download_url": storage.presigned_get(a.storage_key, 300), "expires_in": 300}
