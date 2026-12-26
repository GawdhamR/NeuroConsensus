from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import AuthContext, Role, get_auth_context, require_role
from backend.app.database.models import (
    Acquisition,
    DataSource,
    DataSourceVersion,
    Dataset,
    DatasetAuditRecord,
    DatasetCompatibilityRecord,
    DatasetFingerprintRecord,
    DatasetMetric,
    ExternalValidationRun,
    Job,
    PatientMetric,
    PotentialDatasetOverlap,
    ProtocolDeviation,
    SeizureMetric,
    SourceLicense,
    StudyDefinition,
    StudyRun,
)
from backend.app.database.session import get_db
from backend.app.schemas.api import (
    DataSourceAcquireRequest,
    DatasetEvidenceJobRequest,
    ExternalValidationStudyRequest,
    LeaveOneDatasetOutStudyRequest,
    PreflightSignoffRequest,
    PrimaryStudyRequest,
)
from backend.app.services.jobs import create_job
from backend.app.settings import Settings, get_settings
from neuroconsensus.data_sources.acquire import acquisition_root, verify_registered_source
from neuroconsensus.data_sources.compatibility import DatasetTaskCompatibilityError, require_model_profile_compatibility
from neuroconsensus.data_sources.manifests import read_manifest
from neuroconsensus.data_sources.registry import load_registry
from worker.tasks.jobs import run_job_inline

router = APIRouter()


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


def _sync_registry(db: Session) -> dict[str, tuple[DataSource, DataSourceVersion]]:
    registry = load_registry()
    result: dict[str, tuple[DataSource, DataSourceVersion]] = {}
    for key in registry.keys():
        entry = registry.get(key)
        src = db.scalar(select(DataSource).where(DataSource.source_key == key))
        if src is None:
            src = DataSource(
                source_key=key,
                canonical_name=entry.canonical_name,
                provider=entry.provider,
                provider_dataset_id=entry.provider_dataset_id,
                canonical_url=str(entry.canonical_url),
                doi=entry.doi,
                intended_role=entry.intended_role,
                registry_metadata_json=entry.model_dump(mode="json"),
            )
            db.add(src)
            db.flush()
        else:
            src.canonical_name = entry.canonical_name
            src.provider = entry.provider
            src.provider_dataset_id = entry.provider_dataset_id
            src.canonical_url = str(entry.canonical_url)
            src.doi = entry.doi
            src.intended_role = entry.intended_role
            src.registry_metadata_json = entry.model_dump(mode="json")
        ver = db.scalar(
            select(DataSourceVersion).where(
                DataSourceVersion.data_source_id == src.id,
                DataSourceVersion.version == entry.pinned_version,
            )
        )
        if ver is None:
            ver = DataSourceVersion(
                data_source_id=src.id,
                version=entry.pinned_version,
                observed_latest_version=entry.observed_latest_version,
                is_protocol_pin=True,
                completion_status=entry.completion_status.value,
                metadata_json={
                    "protocol_pin_reason": entry.protocol_pin_reason,
                    "source_drift_note": entry.source_drift_note,
                    "compatibility_class": entry.compatibility_class,
                    "primary_task_compatibility": entry.primary_task_compatibility,
                    "supported_model_profiles": entry.supported_model_profiles,
                    "overlap_risk": entry.overlap_risk,
                },
            )
            db.add(ver)
            db.flush()
        else:
            ver.observed_latest_version = entry.observed_latest_version
            ver.metadata_json = {
                "protocol_pin_reason": entry.protocol_pin_reason,
                "source_drift_note": entry.source_drift_note,
                "compatibility_class": entry.compatibility_class,
                "primary_task_compatibility": entry.primary_task_compatibility,
                "supported_model_profiles": entry.supported_model_profiles,
                "overlap_risk": entry.overlap_risk,
            }
        license_row = db.scalar(select(SourceLicense).where(SourceLicense.data_source_version_id == ver.id))
        if license_row is None:
            license_row = SourceLicense(
                data_source_version_id=ver.id,
                license_id=entry.license,
                attribution_required=False if entry.license == "CC0" else (True if entry.license.startswith("CC-BY") else None),
                commercial_use_allowed=entry.commercial_use_allowed,
                share_alike_required=True if "-SA-" in entry.license else (False if entry.license in {"CC0", "CC-BY-4.0"} else None),
                redistribution_allowed=entry.redistribution_allowed,
                derived_redistribution_allowed=None,
                model_weight_redistribution_allowed=None,
                evidence_json={"registry_verified_at": str(entry.verified_at or ""), "canonical_url": str(entry.canonical_url), "policy": "Raw data are not repackaged into NeuroConsensus release archives even when license redistribution is legally permitted."},
            )
            db.add(license_row)
        result[key] = (src, ver)
    db.commit()
    return result


def _source_payload(db: Session, key: str, src: DataSource, ver: DataSourceVersion, workspace_id: str) -> dict:
    entry = load_registry().get(key)
    acquisition = db.scalar(
        select(Acquisition)
        .where(Acquisition.workspace_id == workspace_id, Acquisition.data_source_version_id == ver.id)
        .order_by(Acquisition.created_at.desc())
    )
    return {
        "key": key,
        "canonical_name": src.canonical_name,
        "provider": src.provider,
        "provider_dataset_id": src.provider_dataset_id,
        "canonical_url": src.canonical_url,
        "doi": src.doi,
        "version": ver.version,
        "observed_latest_version": ver.observed_latest_version,
        "license": entry.license,
        "intended_role": src.intended_role,
        "modality": entry.modality,
        "expected_annotations": entry.expected_annotations,
        "expected_coordinates": entry.expected_coordinates,
        "compatibility_class": entry.compatibility_class,
        "primary_task_compatibility": entry.primary_task_compatibility,
        "supported_model_profiles": entry.supported_model_profiles,
        "overlap_risk": entry.overlap_risk,
        "requires_overlap_resolution": entry.requires_overlap_resolution,
        "source_notes": entry.source_notes,
        "registry_status": ver.completion_status,
        "source_drift_note": entry.source_drift_note,
        "acquisition": None if acquisition is None else {
            "id": acquisition.id,
            "state": acquisition.state,
            "dataset_id": acquisition.dataset_id,
            "bytes_total": acquisition.bytes_total,
            "files_total": acquisition.files_total,
            "dataset_fingerprint": acquisition.dataset_fingerprint,
            "error_code": acquisition.error_code,
        },
    }


@router.get("/api/v1/data-sources")
def list_data_sources(
    ctx: AuthContext = Depends(get_auth_context), db: Session = Depends(get_db)
) -> dict:
    synced = _sync_registry(db)
    return {"items": [_source_payload(db, key, *synced[key], ctx.workspace_id) for key in sorted(synced)]}


@router.get("/api/v1/data-sources/{source_key}")
def get_data_source(
    source_key: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    synced = _sync_registry(db)
    if source_key not in synced:
        raise HTTPException(status_code=404, detail={"code": "DATA_SOURCE_NOT_FOUND"})
    return _source_payload(db, source_key, *synced[source_key], ctx.workspace_id)


@router.post("/api/v1/data-sources/{source_key}/acquire", status_code=202)
def acquire_data_source(
    source_key: str,
    body: DataSourceAcquireRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    synced = _sync_registry(db)
    if source_key not in synced:
        raise HTTPException(status_code=404, detail={"code": "DATA_SOURCE_NOT_FOUND"})
    src, ver = synced[source_key]
    entry = load_registry().get(source_key)
    try:
        entry.assert_version(body.version)
    except Exception as exc:
        raise HTTPException(status_code=409, detail={"code": "DATASET_VERSION_MISMATCH", "message": str(exc)}) from exc
    if entry.provider == "epilepsy_science":
        raise HTTPException(status_code=422, detail={"code": "COLLECTION_REQUIRES_PINNED_CASE", "message": "Acquire a pinned PennEPI case, not the collection root."})
    if not body.license_attested:
        raise HTTPException(status_code=422, detail={"code": "LICENSE_ATTESTATION_REQUIRED"})
    ds = Dataset(
        workspace_id=ctx.workspace_id,
        name=entry.canonical_name,
        source_type="managed",
        status="acquisition_queued",
        deidentified_attested=True,
    )
    db.add(ds); db.flush()
    acq = Acquisition(
        workspace_id=ctx.workspace_id,
        data_source_version_id=ver.id,
        dataset_id=ds.id,
        state="queued",
        details_json={"source_key": source_key, "version": ver.version},
    )
    db.add(acq); db.commit()
    job = create_job(
        db, ctx, "r1_source_acquire", body.idempotency_key,
        {
            "source_key": source_key,
            "version": ver.version,
            "license_attested": True,
            "max_bytes": body.max_bytes,
            "dataset_id": ds.id,
            "acquisition_id": acq.id,
            "data_source_version_id": ver.id,
        },
    )
    acq.job_id = job.id; db.commit()
    _run_or_enqueue(job, settings)
    db.refresh(job)
    return {"job_id": job.id, "dataset_id": ds.id, "acquisition_id": acq.id, "state": job.state}


@router.get("/api/v1/data-sources/{source_key}/manifest")
def data_source_manifest(
    source_key: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    synced = _sync_registry(db)
    if source_key not in synced:
        raise HTTPException(status_code=404, detail={"code": "DATA_SOURCE_NOT_FOUND"})
    _, ver = synced[source_key]
    acq = db.scalar(select(Acquisition).where(
        Acquisition.workspace_id == ctx.workspace_id,
        Acquisition.data_source_version_id == ver.id,
        Acquisition.state == "succeeded",
    ).order_by(Acquisition.created_at.desc()))
    if not acq or not acq.storage_root:
        raise HTTPException(status_code=404, detail={"code": "SOURCE_NOT_ACQUIRED"})
    path = Path(acq.storage_root) / "manifest.json"
    if not path.exists():
        raise HTTPException(status_code=409, detail={"code": "DATASET_INTEGRITY_FAILURE"})
    return read_manifest(path).to_dict()


@router.post("/api/v1/data-sources/{source_key}/verify")
def verify_data_source(
    source_key: str,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    synced = _sync_registry(db)
    if source_key not in synced:
        raise HTTPException(status_code=404, detail={"code": "DATA_SOURCE_NOT_FOUND"})
    result = verify_registered_source(source_key, data_root=Path(settings.real_data_root))
    return JSONResponse(status_code=200 if result.get("passed") else 409, content=result)


@router.get("/api/v1/datasets/{dataset_id}/audit")
def latest_dataset_audit(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == ctx.workspace_id))
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    record = db.scalar(select(DatasetAuditRecord).where(
        DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == ctx.workspace_id
    ).order_by(DatasetAuditRecord.created_at.desc()))
    if record is None:
        return {"dataset_id": dataset_id, "status": "NOT_STARTED", "details": {}}
    return {"dataset_id": dataset_id, "status": record.status, "dataset_fingerprint": record.dataset_fingerprint, "details": record.details_json}


@router.post("/api/v1/datasets/{dataset_id}/preflight", status_code=202)
def start_dataset_preflight(
    dataset_id: str,
    body: DatasetEvidenceJobRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == ctx.workspace_id))
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    job = create_job(db, ctx, "r1_preflight", body.idempotency_key, {"dataset_id": dataset_id})
    _run_or_enqueue(job, settings); db.refresh(job)
    return {"job_id": job.id, "dataset_id": dataset_id, "state": job.state}


@router.post("/api/v1/datasets/{dataset_id}/source-validation", status_code=202)
def start_source_validation(
    dataset_id: str,
    body: DatasetEvidenceJobRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == ctx.workspace_id))
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    version = db.scalar(select(DatasetFingerprintRecord).where(
        DatasetFingerprintRecord.dataset_id == dataset_id, DatasetFingerprintRecord.workspace_id == ctx.workspace_id
    ).order_by(DatasetFingerprintRecord.created_at.desc()))
    source_key = (version.manifest_json or {}).get("source_identifier") if version else None
    if source_key != "pennsieve-530":
        raise HTTPException(status_code=422, detail={"code": "SOURCE_VALIDATION_NOT_DEFINED", "source_key": source_key})
    job = create_job(db, ctx, "r1_source_validation", body.idempotency_key, {"dataset_id": dataset_id, "dataset_key": source_key})
    _run_or_enqueue(job, settings); db.refresh(job)
    return {"job_id": job.id, "dataset_id": dataset_id, "state": job.state}


@router.post("/api/v1/datasets/{dataset_id}/preflight-signoff")
def sign_dataset_preflight(
    dataset_id: str,
    body: PreflightSignoffRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
) -> dict:
    ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == ctx.workspace_id))
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    record = db.scalar(select(DatasetAuditRecord).where(
        DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == ctx.workspace_id
    ).order_by(DatasetAuditRecord.created_at.desc()))
    if record is None or not (record.details_json or {}).get("preflight_automated_passed"):
        raise HTTPException(status_code=409, detail={"code": "PREFLIGHT_AUTOMATED_GATE_NOT_PASSED"})
    details = dict(record.details_json or {})
    observed_patient = str(details.get("preflight_patient") or "")
    if body.patient_id.removeprefix("sub-") != observed_patient.removeprefix("sub-"):
        raise HTTPException(status_code=409, detail={"code": "PREFLIGHT_PATIENT_MISMATCH", "expected": observed_patient})
    expected_sha256 = str(details.get("preflight_report_sha256") or "")
    if not expected_sha256 or body.preflight_report_sha256 != expected_sha256:
        raise HTTPException(status_code=409, detail={"code": "PREFLIGHT_REPORT_HASH_MISMATCH", "expected": expected_sha256 or None})
    confirmations = {
        "trace_and_units": body.confirm_trace,
        "montage_and_reference": body.confirm_montage,
        "event_and_annotation_timing": body.confirm_timing,
        "artifact_handling": body.confirm_artifacts,
        "coordinate_provenance": body.confirm_coordinates,
    }
    if body.disposition == "PASS" and not all(confirmations.values()):
        raise HTTPException(status_code=422, detail={"code": "PREFLIGHT_REVIEW_ATTESTATIONS_REQUIRED", "confirmations": confirmations})
    from datetime import datetime, timezone
    details["manual_preflight_signed"] = body.disposition == "PASS"
    details["preflight_manual_signoff"] = {
        "patient_id": observed_patient,
        "preflight_report_sha256": expected_sha256,
        "disposition": body.disposition,
        "rationale": body.rationale,
        "manual_checks": confirmations,
        "reviewer_subject": ctx.subject,
        "signed_at": datetime.now(timezone.utc).isoformat(),
    }
    record.details_json = details
    if body.disposition == "FAIL":
        record.status = "BLOCKED"
    db.commit()
    return {"dataset_id": dataset_id, "status": record.status, "manual_preflight_signed": details["manual_preflight_signed"], "signoff": details["preflight_manual_signoff"]}


@router.get("/api/v1/datasets/{dataset_id}/provenance")
def dataset_provenance(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    fp = db.scalar(select(DatasetFingerprintRecord).where(
        DatasetFingerprintRecord.dataset_id == dataset_id,
        DatasetFingerprintRecord.workspace_id == ctx.workspace_id,
    ).order_by(DatasetFingerprintRecord.created_at.desc()))
    if fp is None:
        raise HTTPException(status_code=404, detail={"code": "DATASET_PROVENANCE_NOT_AVAILABLE"})
    return {"dataset_id": dataset_id, "fingerprint": fp.fingerprint_sha256, "importer_schema_version": fp.importer_schema_version, "manifest": fp.manifest_json}


@router.get("/api/v1/datasets/{dataset_id}/compatibility")
def dataset_compatibility(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.scalars(select(DatasetCompatibilityRecord).where(
        DatasetCompatibilityRecord.dataset_id == dataset_id,
        DatasetCompatibilityRecord.workspace_id == ctx.workspace_id,
    ).order_by(DatasetCompatibilityRecord.created_at.desc())).all()
    return {"items": [{"source_key": r.source_key, "compatibility_class": r.compatibility_class, "target_definition": r.target_definition, "warnings": r.warnings_json, "details": r.details_json} for r in rows]}


@router.post("/api/v1/datasets/{source_dataset_id}/overlap/{target_dataset_id}/assess", status_code=202)
def assess_overlap(
    source_dataset_id: str,
    target_dataset_id: str,
    body: DatasetEvidenceJobRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    if source_dataset_id == target_dataset_id:
        raise HTTPException(status_code=422, detail={"code": "OVERLAP_REQUIRES_DISTINCT_DATASETS"})
    source_fp = db.scalar(select(DatasetFingerprintRecord).where(
        DatasetFingerprintRecord.dataset_id == source_dataset_id, DatasetFingerprintRecord.workspace_id == ctx.workspace_id
    ).order_by(DatasetFingerprintRecord.created_at.desc()))
    target_fp = db.scalar(select(DatasetFingerprintRecord).where(
        DatasetFingerprintRecord.dataset_id == target_dataset_id, DatasetFingerprintRecord.workspace_id == ctx.workspace_id
    ).order_by(DatasetFingerprintRecord.created_at.desc()))
    if source_fp is None or target_fp is None:
        raise HTTPException(status_code=409, detail={"code": "DATASET_PROVENANCE_NOT_AVAILABLE"})
    source_key = (source_fp.manifest_json or {}).get("source_identifier")
    target_key = (target_fp.manifest_json or {}).get("source_identifier")
    if not source_key or not target_key:
        raise HTTPException(status_code=409, detail={"code": "DATASET_SOURCE_IDENTITY_NOT_AVAILABLE"})
    job = create_job(db, ctx, "r1_overlap_analysis", body.idempotency_key, {
        "source_dataset_id": source_dataset_id, "target_dataset_id": target_dataset_id,
        "source_dataset_key": source_key, "target_dataset_key": target_key,
    })
    _run_or_enqueue(job, settings); db.refresh(job)
    return {"job_id": job.id, "state": job.state, "source_dataset_key": source_key, "target_dataset_key": target_key}


@router.get("/api/v1/datasets/{dataset_id}/overlap")
def dataset_overlap(
    dataset_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    fp = db.scalar(select(DatasetFingerprintRecord).where(
        DatasetFingerprintRecord.dataset_id == dataset_id,
        DatasetFingerprintRecord.workspace_id == ctx.workspace_id,
    ).order_by(DatasetFingerprintRecord.created_at.desc()))
    source_key = None
    if fp and fp.manifest_json:
        source_key = fp.manifest_json.get("source_identifier")
    rows = [] if not source_key else db.scalars(select(PotentialDatasetOverlap).where(
        PotentialDatasetOverlap.workspace_id == ctx.workspace_id,
        ((PotentialDatasetOverlap.source_dataset_key == source_key) | (PotentialDatasetOverlap.target_dataset_key == source_key)),
    )).all()
    return {"dataset_id": dataset_id, "source_key": source_key, "items": [{"source": r.source_dataset_key, "target": r.target_dataset_key, "status": r.status, "evidence": r.evidence_json} for r in rows]}


def _new_study(db: Session, ctx: AuthContext, *, study_type: str, name: str, definition: dict) -> tuple[StudyDefinition, StudyRun]:
    study = StudyDefinition(
        workspace_id=ctx.workspace_id,
        name=name,
        study_type=study_type,
        protocol_version="R1-frozen-2026-07-25",
        frozen=True,
        definition_json=definition,
    )
    db.add(study); db.flush()
    run = StudyRun(workspace_id=ctx.workspace_id, study_definition_id=study.id, state="queued")
    db.add(run); db.commit()
    return study, run


@router.post("/api/v1/studies/primary", status_code=202)
def start_primary_study(
    body: PrimaryStudyRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    if body.dataset_key != "pennsieve-530":
        raise HTTPException(status_code=422, detail={"code": "PRIMARY_PROTOCOL_DATASET_MISMATCH"})
    ds = db.scalar(select(Dataset).where(Dataset.id == body.dataset_id, Dataset.workspace_id == ctx.workspace_id))
    if not ds:
        raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND"})
    _, run = _new_study(db, ctx, study_type="primary_multirater_vs_majority", name="R1 primary multi-rater vs majority", definition={"dataset_key": body.dataset_key, "outer_cv": "LOPO", "endpoint": "patient_macro_brier"})
    run.source_dataset_key = body.dataset_key; db.commit()
    job = create_job(db, ctx, "r1_primary_study", body.idempotency_key, {"study_run_id": run.id, "dataset_id": body.dataset_id, "dataset_key": body.dataset_key})
    run.job_id = job.id; db.commit(); _run_or_enqueue(job, settings); db.refresh(job)
    return {"study_run_id": run.id, "job_id": job.id, "state": job.state}


@router.post("/api/v1/studies/external-validation", status_code=202)
def start_external_study(
    body: ExternalValidationStudyRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    try:
        require_model_profile_compatibility(body.source_dataset_key, body.model_profile)
        require_model_profile_compatibility(body.target_dataset_key, body.model_profile)
    except DatasetTaskCompatibilityError as exc:
        raise HTTPException(status_code=422, detail={
            "code": exc.codes[0],
            "codes": list(exc.codes),
            "dataset_key": exc.dataset_key,
            "model_profile": exc.model_profile,
            "message": str(exc),
        }) from exc
    overlap = db.scalar(select(PotentialDatasetOverlap).where(
        PotentialDatasetOverlap.workspace_id == ctx.workspace_id,
        PotentialDatasetOverlap.source_dataset_key == body.source_dataset_key,
        PotentialDatasetOverlap.target_dataset_key == body.target_dataset_key,
    ).order_by(PotentialDatasetOverlap.created_at.desc()))
    if overlap is None or overlap.status != "NO_EVIDENCE_OF_OVERLAP":
        raise HTTPException(status_code=409, detail={
            "code": "POTENTIAL_COHORT_OVERLAP",
            "status": overlap.status if overlap else "UNRESOLVED",
            "message": "A persisted overlap investigation with NO_EVIDENCE_OF_OVERLAP is required; client assertions are not accepted.",
        })
    for dataset_id in (body.source_dataset_id, body.target_dataset_id):
        if not db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == ctx.workspace_id)):
            raise HTTPException(status_code=404, detail={"code": "DATASET_NOT_FOUND", "dataset_id": dataset_id})
    definition = {**body.model_dump(exclude={"idempotency_key"}), "overlap_status": overlap.status, "overlap_evidence": overlap.evidence_json}
    _, run = _new_study(db, ctx, study_type="external_validation", name=f"R1 external {body.source_dataset_key} -> {body.target_dataset_key}", definition=definition)
    run.source_dataset_key = body.source_dataset_key; run.target_dataset_key = body.target_dataset_key; db.commit()
    job = create_job(db, ctx, "r1_external_validation", body.idempotency_key, {"study_run_id": run.id, **body.model_dump(exclude={"idempotency_key"}), "overlap_status": overlap.status, "overlap_evidence": overlap.evidence_json})
    run.job_id = job.id; db.commit(); _run_or_enqueue(job, settings); db.refresh(job)
    return {"study_run_id": run.id, "job_id": job.id, "state": job.state}


@router.post("/api/v1/studies/leave-one-dataset-out", status_code=202)
def start_leave_one_dataset_out(
    body: LeaveOneDatasetOutStudyRequest,
    ctx: AuthContext = Depends(require_role(Role.RESEARCHER)),
    db: Session = Depends(get_db),
) -> dict:
    if len(body.dataset_ids) != len(body.dataset_keys):
        raise HTTPException(status_code=422, detail={"code": "DATASET_KEY_COUNT_MISMATCH"})
    _, run = _new_study(db, ctx, study_type="leave_one_dataset_out", name="R1 leave-one-dataset-out", definition=body.model_dump(exclude={"idempotency_key"}))
    run.state = "blocked"
    run.result_json = {"status": "BLOCKED", "reason": "LODO requires completed label-harmonization compatibility evidence for all participating real datasets; no synthetic fallback is permitted."}
    db.add(ProtocolDeviation(workspace_id=ctx.workspace_id, study_definition_id=run.study_definition_id, study_run_id=run.id, deviation_code="LODO_COMPATIBILITY_GATE", summary="LODO not executed until all target semantics are compatible", rationale="Prevents invalid concatenation of semantically different SOZ/onset labels", approved_before_rerun=False))
    db.commit()
    return {"study_run_id": run.id, "state": "blocked", "reason": run.result_json["reason"]}


@router.get("/api/v1/studies/{study_run_id}")
def get_study(
    study_run_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> dict:
    run = db.scalar(select(StudyRun).where(StudyRun.id == study_run_id, StudyRun.workspace_id == ctx.workspace_id))
    if not run:
        raise HTTPException(status_code=404, detail={"code": "STUDY_NOT_FOUND"})
    return {"id": run.id, "state": run.state, "source_dataset_key": run.source_dataset_key, "target_dataset_key": run.target_dataset_key, "result": run.result_json, "job_id": run.job_id}


@router.get("/api/v1/studies/{study_run_id}/predictions")
def study_predictions(study_run_id: str, ctx: AuthContext = Depends(get_auth_context), db: Session = Depends(get_db)) -> dict:
    run = db.scalar(select(StudyRun).where(StudyRun.id == study_run_id, StudyRun.workspace_id == ctx.workspace_id))
    if not run: raise HTTPException(status_code=404, detail={"code": "STUDY_NOT_FOUND"})
    return {"study_run_id": study_run_id, "artifact_id": run.result_json.get("predictions_artifact_id"), "status": "AVAILABLE" if run.result_json.get("predictions_artifact_id") else "NOT_AVAILABLE"}


@router.get("/api/v1/studies/{study_run_id}/metrics")
def study_metrics(study_run_id: str, ctx: AuthContext = Depends(get_auth_context), db: Session = Depends(get_db)) -> dict:
    if not db.scalar(select(StudyRun).where(StudyRun.id == study_run_id, StudyRun.workspace_id == ctx.workspace_id)):
        raise HTTPException(status_code=404, detail={"code": "STUDY_NOT_FOUND"})
    d = db.scalars(select(DatasetMetric).where(DatasetMetric.study_run_id == study_run_id, DatasetMetric.workspace_id == ctx.workspace_id)).all()
    p = db.scalars(select(PatientMetric).where(PatientMetric.study_run_id == study_run_id, PatientMetric.workspace_id == ctx.workspace_id)).all()
    s = db.scalars(select(SeizureMetric).where(SeizureMetric.study_run_id == study_run_id, SeizureMetric.workspace_id == ctx.workspace_id)).all()
    return {"dataset": [{"dataset_key": x.dataset_key, "metric": x.metric_name, "value": x.metric_value, "estimable": x.estimable, "details": x.details_json} for x in d], "patient": [{"dataset_key": x.dataset_key, "patient_id": x.patient_id, "metric": x.metric_name, "value": x.metric_value, "estimable": x.estimable} for x in p], "seizure": [{"dataset_key": x.dataset_key, "patient_id": x.patient_id, "seizure_id": x.seizure_id, "metric": x.metric_name, "value": x.metric_value, "estimable": x.estimable} for x in s]}


@router.get("/api/v1/studies/{study_run_id}/figures")
def study_figures(study_run_id: str, ctx: AuthContext = Depends(get_auth_context), db: Session = Depends(get_db)) -> dict:
    run = db.scalar(select(StudyRun).where(StudyRun.id == study_run_id, StudyRun.workspace_id == ctx.workspace_id))
    if not run: raise HTTPException(status_code=404, detail={"code": "STUDY_NOT_FOUND"})
    return {"study_run_id": study_run_id, "items": run.result_json.get("figures", []), "status": "AVAILABLE" if run.result_json.get("figures") else "NOT_AVAILABLE"}
