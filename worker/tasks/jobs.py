from __future__ import annotations

import io
import json
import tempfile
import zipfile
import hashlib
from contextlib import contextmanager
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import delete, select

from backend.app.database.models import (
    AnalysisConfiguration,
    AnnotationSet,
    CalibrationVersion,
    AnnotatorDecision,
    Artifact,
    Channel,
    Dataset,
    DatasetVersion,
    FeatureSetVersion,
    Job,
    ModelVersion,
    Patient,
    Prediction,
    Report,
    ReviewDisposition,
    Seizure,
    UncertaintyComponent,
    Acquisition,
    AcquisitionFile,
    DatasetFingerprintRecord,
    DatasetAuditRecord,
    DatasetCompatibilityRecord,
    DataSourceVersion,
    StudyRun,
    ExternalValidationRun,
    DatasetMetric,
    PatientMetric,
    FoldAssignment,
    PotentialDatasetOverlap,
)
from backend.app.database.session import SessionLocal
from backend.app.services.jobs import update_job
from backend.app.settings import get_settings
from backend.app.storage.base import make_storage
from neuroconsensus.io.annotation_contract import load_annotation_contract
from neuroconsensus.io.bids_audit import audit_bids
from neuroconsensus.io.pennsieve import PennsieveDiscoverSource, stream_public_dataset_zip
from neuroconsensus.pipeline.extract_bids import extract_bids_feature_table
from neuroconsensus.pipeline.inference_bids import extract_bids_inference_feature_table
from neuroconsensus.pipeline.modeling import prediction_diagnostics, train_study_model
from neuroconsensus.reporting.exports import reproducible_html_report, rows_to_safe_csv
from neuroconsensus.reporting.receipt import AnalysisReceipt, stable_config_hash
from neuroconsensus import __version__
from neuroconsensus.pipeline.visualization_artifacts import build_waveform_previews
from neuroconsensus.data_sources.acquire import acquire_registered_source
from neuroconsensus.data_sources.manifests import read_manifest
from neuroconsensus.data_sources.registry import load_registry
from neuroconsensus.data_sources.overlap import OverlapStatus, assess_dataset_overlap, identity_registry_from_bids
from neuroconsensus.data_sources.importers.pennsieve530 import canonicalize_pennsieve530
from neuroconsensus.validation.preflight import run_preflight, write_preflight_report
from neuroconsensus.validation.source_agreement import reproduce_dataset530_agreement, write_source_validation_report
from neuroconsensus.studies.external import validate_external_transfer
from neuroconsensus.evaluation.metrics import expert_brier
from neuroconsensus.evaluation.study_metrics import patient_cluster_bootstrap
from neuroconsensus.evaluation.uncertainty_study import patient_exclusive_uncertainty
from worker.celery_app import celery_app


def _latest_dataset_version(db, workspace_id: str, dataset_id: str):
    return db.scalar(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id, DatasetVersion.workspace_id == workspace_id)
        .order_by(DatasetVersion.created_at.desc())
    )


def _persist_artifact(db, storage, workspace_id: str, key: str, data: bytes, media_type: str) -> Artifact:
    sha, size = storage.put_bytes(key, data)
    artifact = Artifact(workspace_id=workspace_id, storage_key=key, sha256=sha, media_type=media_type, size_bytes=size)
    db.add(artifact); db.flush()
    return artifact


def _load_feature_frame(db, storage, workspace_id: str, dataset_id: str) -> tuple[pd.DataFrame, FeatureSetVersion]:
    fs = db.scalar(
        select(FeatureSetVersion)
        .where(FeatureSetVersion.workspace_id == workspace_id, FeatureSetVersion.dataset_id == dataset_id)
        .order_by(FeatureSetVersion.created_at.desc())
    )
    if not fs or not fs.artifact_id:
        raise ValueError("feature extraction must succeed before model training or prediction")
    artifact = db.scalar(select(Artifact).where(Artifact.id == fs.artifact_id, Artifact.workspace_id == workspace_id))
    if not artifact:
        raise ValueError("feature artifact metadata is missing")
    return pd.read_csv(io.BytesIO(storage.get_bytes(artifact.storage_key))), fs


def _finite_or_none(value):
    try:
        import math
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _persist_dataset_index(db, storage, job: Job, dataset_id: str, frame: pd.DataFrame, root: Path) -> dict:
    workspace_id = job.workspace_id
    old_sets = db.scalars(
        select(AnnotationSet.id).where(AnnotationSet.workspace_id == workspace_id, AnnotationSet.dataset_id == dataset_id)
    ).all()
    if old_sets:
        db.execute(delete(AnnotatorDecision).where(AnnotatorDecision.annotation_set_id.in_(old_sets)))
    db.execute(delete(AnnotationSet).where(AnnotationSet.workspace_id == workspace_id, AnnotationSet.dataset_id == dataset_id))
    db.execute(delete(Channel).where(Channel.workspace_id == workspace_id, Channel.dataset_id == dataset_id))
    db.execute(delete(Seizure).where(Seizure.workspace_id == workspace_id, Seizure.dataset_id == dataset_id))
    db.execute(delete(Patient).where(Patient.workspace_id == workspace_id, Patient.dataset_id == dataset_id))
    db.flush()

    patients: dict[str, Patient] = {}
    for patient_id in sorted(frame["patient_id"].astype(str).unique()):
        patient = Patient(workspace_id=workspace_id, dataset_id=dataset_id, research_id=patient_id)
        db.add(patient); db.flush(); patients[patient_id] = patient

    previews = {(p.patient_id, p.seizure_id): p for p in build_waveform_previews(root)}
    channels: dict[tuple[str, str], Channel] = {}
    seizure_records: dict[tuple[str, str], Seizure] = {}
    for (patient_id, seizure_id), group in frame.groupby(["patient_id", "seizure_id"], sort=True):
        patient_id = str(patient_id); seizure_id = str(seizure_id)
        preview = previews.get((patient_id, seizure_id))
        waveform_artifact_id = None
        if preview is not None:
            key = f"workspaces/{workspace_id}/datasets/{dataset_id}/waveform-previews/{job.id}-{patient_id}-{seizure_id}.npz"
            artifact = _persist_artifact(db, storage, workspace_id, key, preview.npz_bytes, "application/x-npz")
            waveform_artifact_id = artifact.id
        first = group.iloc[0]
        seizure = Seizure(
            workspace_id=workspace_id,
            dataset_id=dataset_id,
            patient_id=patients[patient_id].id,
            research_id=seizure_id,
            seizure_type=str(first.get("seizure_type", "unknown")),
            onset_s=_finite_or_none(first.get("consensus_ueo_s")),
            spread_s=_finite_or_none(first.get("spread_time_s")),
            sampling_frequency_hz=_finite_or_none(first.get("sfreq")),
            source_recording=str(first.get("source_recording", "")) or None,
            waveform_artifact_id=waveform_artifact_id,
            preview_start_s=preview.start_s if preview else None,
            preview_end_s=preview.end_s if preview else None,
        )
        db.add(seizure); db.flush(); seizure_records[(patient_id, seizure_id)] = seizure
        for row in group.to_dict(orient="records"):
            channel = Channel(
                workspace_id=workspace_id,
                dataset_id=dataset_id,
                seizure_id=seizure.id,
                name=str(row["electrode_id"]),
                status="good",
                x_mm=_finite_or_none(row.get("x_mm")),
                y_mm=_finite_or_none(row.get("y_mm")),
                z_mm=_finite_or_none(row.get("z_mm")),
            )
            db.add(channel); db.flush(); channels[(patient_id, seizure_id, channel.name)] = channel

    skipped_decisions = 0
    annotation_decisions = 0
    annotation_contract = root / "neuroconsensus_annotations.tsv"
    if annotation_contract.exists():
        annotation_set = AnnotationSet(workspace_id=workspace_id, dataset_id=dataset_id, version="canonical-v1")
        db.add(annotation_set); db.flush()
        for decision in load_annotation_contract(root):
            channel = channels.get((decision.patient_id, decision.seizure_id, decision.channel_name))
            seizure = seizure_records.get((decision.patient_id, decision.seizure_id))
            if channel is None or seizure is None:
                skipped_decisions += 1
                continue
            db.add(
                AnnotatorDecision(
                    workspace_id=workspace_id,
                    annotation_set_id=annotation_set.id,
                    seizure_id=seizure.id,
                    channel_id=channel.id,
                    annotator_code=decision.annotator_code,
                    onset=decision.onset,
                    spread=decision.spread,
                )
            )
            annotation_decisions += 1
    extraction_mode = "labeled" if annotation_contract.exists() else "unlabeled_inference"
    config = {
        "preprocessing_version": "primary-100hz-v1",
        "source": "frozen-protocol" if extraction_mode == "labeled" else "explicit-bids-event-inference",
        "extraction_mode": extraction_mode,
    }
    db.add(
        AnalysisConfiguration(
            workspace_id=workspace_id, dataset_id=dataset_id, job_id=job.id,
            name=f"feature-extraction-{job.id}",
            config_sha256=stable_config_hash(config),
            body_json=config,
        )
    )
    db.commit()
    return {
        "patients_indexed": len(patients),
        "seizures_indexed": len(seizure_records),
        "channels_indexed": len(channels),
        "annotation_decisions": annotation_decisions,
        "annotation_decisions_skipped": skipped_decisions,
        "extraction_mode": extraction_mode,
        "waveform_previews": sum(1 for p in previews if p in {(str(a), str(b)) for a, b in frame[["patient_id", "seizure_id"]].drop_duplicates().itertuples(index=False, name=None)}),
    }



@contextmanager
def _materialized_dataset_root(storage, version: DatasetVersion):
    source_root = (version.metadata_json or {}).get("source_root")
    if source_root:
        root = Path(source_root)
        if not root.exists():
            raise FileNotFoundError(f"registered real-data source root is unavailable: {root}")
        yield root
        return
    if not version.storage_key:
        raise ValueError("dataset version has neither immutable source_root nor uploaded archive")
    with tempfile.TemporaryDirectory(prefix="nc-data-") as td:
        archive = Path(td) / "dataset.zip"
        storage.get_file(version.storage_key, archive)
        from neuroconsensus.io.safe_archive import safe_extract_zip
        extracted = Path(td) / "extracted"
        safe_extract_zip(archive, extracted)
        yield extracted


def _safe_metric_value(value):
    try:
        v = float(value)
        return v if pd.notna(v) and abs(v) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _delta_brier_ci(frame: pd.DataFrame, majority_prob, multirater_prob) -> tuple[float, float]:
    work = frame[["patient_id", "onset_votes", "n_onset_annotators"]].copy()
    work["_majority"] = majority_prob
    work["_multirater"] = multirater_prob
    def metric(sample: pd.DataFrame) -> float:
        k = sample["onset_votes"].to_numpy(int)
        n = sample["n_onset_annotators"].to_numpy(int)
        return expert_brier(sample["_majority"].to_numpy(float), k, n) - expert_brier(sample["_multirater"].to_numpy(float), k, n)
    return patient_cluster_bootstrap(work, metric, n_boot=2000, seed=5302026)


def _check_cancel(db, job: Job) -> None:
    db.refresh(job)
    if job.cancel_requested:
        update_job(db, job, state="cancelled", stage="cancelled")
        raise InterruptedError("job cancellation requested")

def run_job_inline(job_id: str) -> dict:
    settings = get_settings()
    storage = make_storage(settings)
    with SessionLocal() as db:
        job = db.scalar(select(Job).where(Job.id == job_id))
        if not job:
            raise ValueError("job not found")
        if job.cancel_requested:
            update_job(db, job, state="cancelled", stage="cancelled")
            return {"state": "cancelled"}
        job.attempt += 1
        db.commit()
        update_job(db, job, state="running", progress=0.05, stage="starting")
        try:
            if job.job_type == "r1_source_acquire":
                dataset_id = str(job.input_json["dataset_id"])
                acquisition_id = str(job.input_json["acquisition_id"])
                source_key = str(job.input_json["source_key"])
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                acq = db.scalar(select(Acquisition).where(Acquisition.id == acquisition_id, Acquisition.workspace_id == job.workspace_id))
                if not ds or not acq:
                    raise ValueError("source acquisition control record is missing")
                acq.state = "running"; db.commit()
                update_job(db, job, progress=0.1, stage="acquiring_versioned_source")
                registry = load_registry()
                entry = registry.get(source_key)
                def progress(downloaded: int, total: int | None):
                    frac = min(0.78, 0.1 + 0.68 * (downloaded / total)) if total else 0.25
                    update_job(db, job, progress=frac, stage="streaming_raw_data")
                def cancelled():
                    db.refresh(job)
                    return bool(job.cancel_requested)
                summary = acquire_registered_source(
                    source_key, data_root=Path(settings.real_data_root), registry=registry,
                    requested_version=job.input_json.get("version"),
                    license_attested=bool(job.input_json.get("license_attested")),
                    max_bytes=job.input_json.get("max_bytes") or settings.max_upload_bytes,
                    cancel=cancelled, on_progress=progress,
                )
                update_job(db, job, progress=0.82, stage="persisting_manifest")
                manifest = read_manifest(summary.manifest_path)
                acq.state = "succeeded"
                acq.storage_root = str(summary.root)
                acq.bytes_total = summary.bytes
                acq.files_total = summary.files
                acq.manifest_sha256 = hashlib.sha256(summary.manifest_path.read_bytes()).hexdigest()
                acq.dataset_fingerprint = summary.dataset_fingerprint
                acq.details_json = {**acq.details_json, "provider": summary.provider, "provenance_path": str(summary.provenance_path)}
                for f in manifest.files:
                    db.add(AcquisitionFile(
                        acquisition_id=acq.id, relative_path=f.relative_path, bytes=f.bytes, sha256=f.sha256,
                        source_uri=f.source_uri, etag=f.etag, local_object_key=f.local_object_key,
                    ))
                version = DatasetVersion(
                    workspace_id=job.workspace_id, dataset_id=dataset_id,
                    fingerprint_sha256=summary.dataset_fingerprint, storage_key=None,
                    importer_version=__version__, schema_version=registry.importer_schema_version,
                    metadata_json={
                        "source_key": source_key, "source_root": str(summary.root / "source"),
                        "manifest_path": str(summary.manifest_path), "pinned_version": summary.version,
                        "doi": entry.doi, "license": entry.license, "synthetic_substitution": False,
                    },
                )
                db.add(version); db.flush()
                ds.current_version_id = version.id; ds.status = "acquired"
                db.add(DatasetFingerprintRecord(
                    workspace_id=job.workspace_id, dataset_id=dataset_id,
                    data_source_version_id=job.input_json.get("data_source_version_id"),
                    fingerprint_sha256=summary.dataset_fingerprint, importer_schema_version=registry.importer_schema_version,
                    manifest_json=manifest.to_dict(),
                ))
                db.add(DatasetCompatibilityRecord(
                    workspace_id=job.workspace_id, dataset_id=dataset_id, source_key=source_key,
                    compatibility_class=entry.compatibility_class, target_definition=entry.expected_annotations,
                    warnings_json=[entry.source_drift_note] if entry.source_drift_note else [],
                    details_json={"pinned_version": entry.pinned_version, "observed_latest_version": entry.observed_latest_version},
                ))
                db.commit()
                output = {**summary.to_dict(), "dataset_id": dataset_id, "dataset_version_id": version.id, "synthetic_substitution": False}
            elif job.job_type == "r1_preflight":
                dataset_id = str(job.input_json["dataset_id"])
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                version = _latest_dataset_version(db, job.workspace_id, dataset_id)
                if not ds or not version:
                    raise ValueError("dataset has no materialized version")
                audit = db.scalar(select(DatasetAuditRecord).where(
                    DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == job.workspace_id
                ).order_by(DatasetAuditRecord.created_at.desc()))
                if not audit or audit.status not in {"TESTED_LOCALLY", "INTEGRATED_END_TO_END", "VALIDATED_ON_REAL_DATA", "EXTERNALLY_VALIDATED"}:
                    raise ValueError("structural dataset audit must pass before one-patient preflight")
                update_job(db, job, progress=0.2, stage="bounded_patient_preflight")
                with _materialized_dataset_root(storage, version) as extracted:
                    result = run_preflight(extracted)
                with tempfile.TemporaryDirectory(prefix="nc-preflight-") as td:
                    json_path = Path(td) / "preflight-patient.json"
                    html_path = Path(td) / "preflight-patient.html"
                    write_preflight_report(result, json_path=json_path, html_path=html_path)
                    prefix = f"workspaces/{job.workspace_id}/datasets/{dataset_id}/r1/preflight"
                    json_bytes = json_path.read_bytes()
                    html_bytes = html_path.read_bytes()
                    preflight_report_sha256 = hashlib.sha256(json_bytes).hexdigest()
                    json_artifact = _persist_artifact(db, storage, job.workspace_id, f"{prefix}/{job.id}.json", json_bytes, "application/json")
                    html_artifact = _persist_artifact(db, storage, job.workspace_id, f"{prefix}/{job.id}.html", html_bytes, "text/html")
                details = dict(audit.details_json or {})
                details.update({
                    "preflight_automated_passed": result.passed_automated,
                    "preflight_patient": result.patient_id,
                    "preflight_selection_rule": result.selection_rule,
                    "preflight_report_sha256": preflight_report_sha256,
                    "preflight_json_artifact_id": json_artifact.id,
                    "preflight_html_artifact_id": html_artifact.id,
                    "manual_preflight_signed": False,
                    "preflight_warnings": result.warnings,
                    "preflight_errors": result.errors,
                })
                audit.details_json = details
                if not result.passed_automated:
                    audit.status = "BLOCKED"
                db.commit()
                output = {
                    "dataset_id": dataset_id, "status": "TESTED_LOCALLY" if result.passed_automated else "BLOCKED",
                    "patient_id": result.patient_id, "automated_passed": result.passed_automated,
                    "preflight_report_sha256": preflight_report_sha256,
                    "manual_signoff_required": True, "json_artifact_id": json_artifact.id, "html_artifact_id": html_artifact.id,
                }
            elif job.job_type == "r1_source_validation":
                dataset_id = str(job.input_json["dataset_id"])
                if job.input_json.get("dataset_key") != "pennsieve-530":
                    raise ValueError("source-paper technical validation is only frozen for pennsieve-530")
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                version = _latest_dataset_version(db, job.workspace_id, dataset_id)
                if not ds or not version:
                    raise ValueError("dataset has no materialized version")
                audit = db.scalar(select(DatasetAuditRecord).where(
                    DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == job.workspace_id
                ).order_by(DatasetAuditRecord.created_at.desc()))
                if not audit or audit.status not in {"TESTED_LOCALLY", "INTEGRATED_END_TO_END", "VALIDATED_ON_REAL_DATA", "EXTERNALLY_VALIDATED"}:
                    raise ValueError("structural dataset audit must pass before source agreement reproduction")
                update_job(db, job, progress=0.15, stage="canonicalizing_source_annotations")
                fingerprint = version.fingerprint_sha256 or "unknown"
                derived_dir = Path(settings.real_data_root) / "derived" / dataset_id / fingerprint
                derived_dir.mkdir(parents=True, exist_ok=True)
                canonical_path = derived_dir / "neuroconsensus_annotations.tsv"
                with _materialized_dataset_root(storage, version) as extracted:
                    canonical = canonicalize_pennsieve530(extracted, output=canonical_path)
                update_job(db, job, progress=0.55, stage="reproducing_source_agreement")
                result = reproduce_dataset530_agreement(
                    canonical_path, Path(__file__).resolve().parents[2] / "configs/datasets/pennsieve-530-source-validation.yaml"
                )
                with tempfile.TemporaryDirectory(prefix="nc-source-validation-") as td:
                    json_path = Path(td) / "source-validation.json"
                    html_path = Path(td) / "source-validation.html"
                    write_source_validation_report(result, json_path=json_path, html_path=html_path)
                    prefix = f"workspaces/{job.workspace_id}/datasets/{dataset_id}/r1/source-validation"
                    json_artifact = _persist_artifact(db, storage, job.workspace_id, f"{prefix}/{job.id}.json", json_path.read_bytes(), "application/json")
                    html_artifact = _persist_artifact(db, storage, job.workspace_id, f"{prefix}/{job.id}.html", html_path.read_bytes(), "text/html")
                version.metadata_json = {**(version.metadata_json or {}), "canonical_annotations_path": str(canonical_path), "canonicalization_summary": canonical.to_dict()}
                details = dict(audit.details_json or {})
                details.update({
                    "source_validation_passed": bool(result["passed"]),
                    "source_validation": result,
                    "canonical_annotations_path": str(canonical_path),
                    "source_validation_json_artifact_id": json_artifact.id,
                    "source_validation_html_artifact_id": html_artifact.id,
                })
                audit.details_json = details
                if not result["passed"]:
                    audit.status = "BLOCKED"
                db.commit()
                if not result["passed"]:
                    raise ValueError("Pennsieve 530 source agreement reproduction failed frozen tolerance")
                output = {
                    "dataset_id": dataset_id, "status": "TESTED_LOCALLY", "source_validation_passed": True,
                    "canonicalization": canonical.to_dict(), "comparisons": result["comparisons"],
                    "json_artifact_id": json_artifact.id, "html_artifact_id": html_artifact.id,
                }
            elif job.job_type == "r1_overlap_analysis":
                source_dataset_id = str(job.input_json["source_dataset_id"])
                target_dataset_id = str(job.input_json["target_dataset_id"])
                source_key = str(job.input_json["source_dataset_key"])
                target_key = str(job.input_json["target_dataset_key"])
                if source_dataset_id == target_dataset_id or source_key == target_key:
                    raise ValueError("source and target cohorts must be distinct for overlap analysis")
                source_version = _latest_dataset_version(db, job.workspace_id, source_dataset_id)
                target_version = _latest_dataset_version(db, job.workspace_id, target_dataset_id)
                if not source_version or not target_version:
                    raise ValueError("both source and target datasets must be acquired/materialized")
                registry = load_registry()
                update_job(db, job, progress=0.2, stage="building_patient_identity_registries")
                with _materialized_dataset_root(storage, source_version) as source_root:
                    source_identity = identity_registry_from_bids(
                        source_root, dataset_key=source_key, source_publication=registry.get(source_key).source_publication
                    )
                with _materialized_dataset_root(storage, target_version) as target_root:
                    target_identity = identity_registry_from_bids(
                        target_root, dataset_key=target_key, source_publication=registry.get(target_key).source_publication
                    )
                result = assess_dataset_overlap(source_identity, target_identity)
                update_job(db, job, progress=0.8, stage="persisting_overlap_evidence")
                record = PotentialDatasetOverlap(
                    workspace_id=job.workspace_id, source_dataset_key=source_key, target_dataset_key=target_key,
                    status=result["status"], evidence_json={
                        **result,
                        "source_dataset_id": source_dataset_id, "target_dataset_id": target_dataset_id,
                        "source_dataset_fingerprint": source_version.fingerprint_sha256,
                        "target_dataset_fingerprint": target_version.fingerprint_sha256,
                    },
                )
                db.add(record); db.commit()
                output = {"overlap_record_id": record.id, **record.evidence_json}
            elif job.job_type == "r1_primary_study":
                run = db.scalar(select(StudyRun).where(StudyRun.id == job.input_json["study_run_id"], StudyRun.workspace_id == job.workspace_id))
                if not run:
                    raise ValueError("study run not found")
                dataset_id = str(job.input_json["dataset_id"])
                if job.input_json.get("dataset_key") != "pennsieve-530":
                    raise ValueError("primary confirmatory study is frozen to pennsieve-530")
                audit = db.scalar(select(DatasetAuditRecord).where(
                    DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == job.workspace_id
                ).order_by(DatasetAuditRecord.created_at.desc()))
                if not audit or not audit.details_json.get("source_validation_passed"):
                    run.state = "blocked"
                    run.result_json = {"status": "BLOCKED", "reason": "Pennsieve 530 source agreement reproduction gate has not passed."}
                    db.commit()
                    raise ValueError(run.result_json["reason"])
                if not audit.details_json.get("manual_preflight_signed"):
                    run.state = "blocked"
                    run.result_json = {"status": "BLOCKED", "reason": "One-patient real-data preflight has not been signed as passing."}
                    db.commit()
                    raise ValueError(run.result_json["reason"])
                frame, _ = _load_feature_frame(db, storage, job.workspace_id, dataset_id)
                update_job(db, job, progress=0.15, stage="training_majority_lopo")
                majority = train_study_model(frame, target="onset", label_mode="majority", algorithm="elastic_net")
                _check_cancel(db, job)
                update_job(db, job, progress=0.5, stage="training_multirater_lopo")
                multirater = train_study_model(frame, target="onset", label_mode="soft", algorithm="elastic_net")
                _check_cancel(db, job)
                delta = float(majority.metrics["patient_macro_expert_brier"] - multirater.metrics["patient_macro_expert_brier"])
                ci = _delta_brier_ci(frame, majority.outer_probability, multirater.outer_probability)
                update_job(db, job, progress=0.7, stage="patient_exclusive_uncertainty_and_abstention")
                uncertainty = patient_exclusive_uncertainty(frame, multirater, n_members=20, seed=5302026)
                uncertainty_rows = uncertainty["row_table"].copy()
                pred = frame[["patient_id", "seizure_id", "electrode_id", "onset_votes", "n_onset_annotators"]].copy()
                pred["majority_supervision_probability"] = majority.outer_probability
                pred["multirater_supervision_probability"] = multirater.outer_probability
                for column in (
                    "predicted_clinical_ambiguity", "epistemic_uncertainty", "epistemic_threshold",
                    "ood_score", "ood_threshold", "ood", "signal_quality_uncertainty", "methodological_instability",
                ):
                    if column in uncertainty_rows:
                        pred[column] = uncertainty_rows[column].to_numpy()
                pred["abstention_reasons"] = ""
                epi_mask = pred["epistemic_uncertainty"] > pred["epistemic_threshold"]
                ood_mask = pred["ood"].astype(bool)
                quality_mask = pred["signal_quality_uncertainty"].to_numpy(float) > 0.5
                reasons = []
                for i in range(len(pred)):
                    row_reasons: list[str] = []
                    if bool(epi_mask.iloc[i]): row_reasons.append("HIGH_EPISTEMIC_UNCERTAINTY")
                    if bool(ood_mask.iloc[i]): row_reasons.append("OUT_OF_DISTRIBUTION")
                    if bool(quality_mask[i]): row_reasons.append("POOR_SIGNAL_QUALITY")
                    reasons.append("|".join(row_reasons))
                pred["abstention_reasons"] = reasons
                pred["abstained"] = pred["abstention_reasons"].astype(str).str.len() > 0
                csv_bytes = rows_to_safe_csv(pred.to_dict(orient="records"))
                artifact = _persist_artifact(db, storage, job.workspace_id, f"workspaces/{job.workspace_id}/studies/{run.id}/outer-fold-predictions.csv", csv_bytes, "text/csv")
                uncertainty_payload = {
                    "epistemic_vs_observed_ambiguity_spearman": _safe_metric_value(uncertainty["epistemic_vs_observed_ambiguity_spearman"]),
                    "risk_coverage": uncertainty["risk_coverage"],
                    "thresholds_patient_exclusive": uncertainty["thresholds_patient_exclusive"],
                    "outer_predictions_patient_exclusive": uncertainty["outer_predictions_patient_exclusive"],
                    "abstention": {
                        "rows": int(len(pred)), "abstained_rows": int(pred["abstained"].sum()),
                        "abstention_rate": float(pred["abstained"].mean()),
                        "reason_counts": {
                            code: int(pred["abstention_reasons"].astype(str).str.contains(code, regex=False).sum())
                            for code in ("HIGH_EPISTEMIC_UNCERTAINTY", "OUT_OF_DISTRIBUTION", "POOR_SIGNAL_QUALITY")
                        },
                    },
                }
                uncertainty_artifact = _persist_artifact(
                    db, storage, job.workspace_id, f"workspaces/{job.workspace_id}/studies/{run.id}/uncertainty-abstention.json",
                    json.dumps(uncertainty_payload, indent=2, sort_keys=True).encode(), "application/json",
                )
                for pid in sorted(frame["patient_id"].astype(str).unique()):
                    db.add(FoldAssignment(workspace_id=job.workspace_id, study_run_id=run.id, dataset_key="pennsieve-530", patient_id=pid, outer_fold=f"heldout:{pid}", split="test", assignment_json={"rule": "leave-one-patient-out"}))
                for name, value in {
                    "delta_brier": delta,
                    "delta_brier_ci95_low": ci[0],
                    "delta_brier_ci95_high": ci[1],
                    "majority_patient_macro_brier": majority.metrics.get("patient_macro_expert_brier"),
                    "multirater_patient_macro_brier": multirater.metrics.get("patient_macro_expert_brier"),
                    "multirater_ndcg_at_5": multirater.metrics.get("ndcg_at_5"),
                    "multirater_auprc": multirater.metrics.get("auprc"),
                    "multirater_auroc": multirater.metrics.get("auroc"),
                    "multirater_log_loss": multirater.metrics.get("log_loss"),
                    "multirater_ece_10_equal_width": multirater.metrics.get("ece_10_equal_width"),
                    "multirater_calibration_slope": multirater.metrics.get("calibration_slope"),
                    "multirater_calibration_intercept": multirater.metrics.get("calibration_intercept"),
                    "abstention_rate": uncertainty_payload["abstention"]["abstention_rate"],
                    "epistemic_vs_observed_ambiguity_spearman": uncertainty_payload["epistemic_vs_observed_ambiguity_spearman"],
                }.items():
                    db.add(DatasetMetric(workspace_id=job.workspace_id, study_run_id=run.id, dataset_key="pennsieve-530", metric_name=name, metric_value=_safe_metric_value(value), estimable=_safe_metric_value(value) is not None, details_json={}))
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                if ds is not None:
                    ds.status = "model_evaluation"
                run.state = "succeeded"
                run.result_json = {
                    "status": "VALIDATED_ON_REAL_DATA", "primary_effect_delta_brier": delta,
                    "patient_cluster_bootstrap_ci95": [ci[0], ci[1]],
                    "majority_metrics": majority.metrics, "multirater_metrics": multirater.metrics,
                    "calibration_methods": multirater.calibration_methods,
                    "uncertainty": uncertainty_payload,
                    "predictions_artifact_id": artifact.id, "uncertainty_artifact_id": uncertainty_artifact.id,
                    "hypothesis_supported": bool(ci[0] > 0),
                    "sensitivity_attached": bool("methodological_instability" in frame and frame["methodological_instability"].notna().any()),
                }
                db.commit()
                output = run.result_json
            elif job.job_type == "r1_external_validation":
                run = db.scalar(select(StudyRun).where(StudyRun.id == job.input_json["study_run_id"], StudyRun.workspace_id == job.workspace_id))
                if not run:
                    raise ValueError("study run not found")
                if job.input_json.get("overlap_status") != "NO_EVIDENCE_OF_OVERLAP":
                    run.state = "blocked"; run.result_json = {"status": "BLOCKED", "reason": "POTENTIAL_COHORT_OVERLAP"}; db.commit()
                    raise ValueError("external validation requires NO_EVIDENCE_OF_OVERLAP")
                source_frame, _ = _load_feature_frame(db, storage, job.workspace_id, str(job.input_json["source_dataset_id"]))
                target_frame, _ = _load_feature_frame(db, storage, job.workspace_id, str(job.input_json["target_dataset_id"]))
                update_job(db, job, progress=0.25, stage="frozen_source_training")
                result = validate_external_transfer(
                    source_frame, target_frame, source_dataset=str(job.input_json["source_dataset_key"]),
                    target_dataset=str(job.input_json["target_dataset_key"]), overlap_status=OverlapStatus.NO_EVIDENCE_OF_OVERLAP,
                    target_definition=str(job.input_json["target_definition"]), label_target="onset", label_mode="soft",
                    model_profile=str(job.input_json.get("model_profile", "NC-ONSET-CROSSCOHORT-CORE")),
                )
                csv_bytes = rows_to_safe_csv(result.predictions.to_dict(orient="records"))
                artifact = _persist_artifact(db, storage, job.workspace_id, f"workspaces/{job.workspace_id}/studies/{run.id}/frozen-external-predictions.csv", csv_bytes, "text/csv")
                ext = ExternalValidationRun(
                    workspace_id=job.workspace_id, study_run_id=run.id, source_dataset_key=result.source_dataset, target_dataset_key=result.target_dataset,
                    overlap_status=result.overlap_status, target_definition=result.target_definition, metrics_json=result.metrics,
                    calibration_shift_json=result.calibration_shift, ood_json=result.ood_summary,
                    abstention_json={"status": "REQUIRES_CASE_LEVEL_SIGNAL_QUALITY_AND_SCHEMA_GATES"},
                )
                db.add(ext)
                for name, value in result.metrics.items():
                    db.add(DatasetMetric(workspace_id=job.workspace_id, study_run_id=run.id, dataset_key=result.target_dataset, metric_name=name, metric_value=_safe_metric_value(value), estimable=_safe_metric_value(value) is not None, details_json={"mode": "frozen_external"}))
                run.state = "succeeded"
                run.result_json = {
                    "status": "EXTERNALLY_VALIDATED", "source_dataset": result.source_dataset, "target_dataset": result.target_dataset,
                    "overlap_status": result.overlap_status, "metrics": result.metrics, "ood": result.ood_summary, "predictions_artifact_id": artifact.id,
                    "frozen_feature_schema_hash": result.frozen_feature_schema_hash, "frozen_prediction_sha256": result.frozen_prediction_sha256,
                    "calibration_shift": result.calibration_shift, "model_profile": result.model_profile,
                }
                db.commit(); output = run.result_json
            elif job.job_type == "pennsieve_import":
                dataset_id = job.input_json["dataset_id"]
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                if not ds or ds.source_type != "pennsieve":
                    raise ValueError("managed dataset is not configured as a Pennsieve source")
                if not bool(job.input_json.get("license_attested")):
                    raise ValueError("Pennsieve license attestation is required")
                source = PennsieveDiscoverSource(
                    dataset_id=int(job.input_json["discover_dataset_id"]),
                    version_id=int(job.input_json["version_id"]),
                )
                update_job(db, job, progress=0.15, stage="downloading_pennsieve")
                _check_cancel(db, job)
                with tempfile.TemporaryDirectory(prefix="nc-pennsieve-") as td:
                    archive = Path(td) / "dataset.zip"
                    sha, size = stream_public_dataset_zip(
                        source, archive, max_bytes=settings.max_upload_bytes
                    )
                    update_job(db, job, progress=0.75, stage="validating_archive")
                    _check_cancel(db, job)
                    from neuroconsensus.io.safe_archive import inspect_zip
                    inspect_zip(archive)
                    key = (
                        f"workspaces/{job.workspace_id}/datasets/{dataset_id}/pennsieve/"
                        f"discover-{source.dataset_id}-v{source.version_id}-{job.id}.zip"
                    )
                    stored_sha, stored_size = storage.put_file(key, archive)
                    if stored_sha != sha or stored_size != size:
                        raise ValueError("Pennsieve object-store checksum/size mismatch")
                version = DatasetVersion(
                    workspace_id=job.workspace_id, dataset_id=dataset_id,
                    fingerprint_sha256=sha, storage_key=key,
                    metadata_json={
                        "source": "pennsieve_discover",
                        "discover_dataset_id": source.dataset_id,
                        "version_id": source.version_id,
                        "download_url": source.download_url,
                        "license_attested": True,
                    },
                )
                db.add(version); db.flush()
                ds.current_version_id = version.id; ds.status = "uploaded"; db.commit()
                output = {
                    "dataset_id": dataset_id, "dataset_version_id": version.id,
                    "fingerprint_sha256": sha, "size_bytes": size,
                    "source": "pennsieve_discover", "discover_dataset_id": source.dataset_id,
                    "version_id": source.version_id,
                }
            elif job.job_type in {"dataset_audit", "feature_extract"}:
                dataset_id = job.input_json["dataset_id"]
                ds = db.scalar(select(Dataset).where(Dataset.id == dataset_id, Dataset.workspace_id == job.workspace_id))
                version = _latest_dataset_version(db, job.workspace_id, dataset_id)
                if not ds or not version:
                    raise ValueError("dataset has no materialized version")
                with _materialized_dataset_root(storage, version) as extracted:
                    if job.job_type == "dataset_audit":
                        update_job(db, job, progress=0.55, stage="auditing_bids")
                        _check_cancel(db, job)
                        result = audit_bids(extracted, deep_hash=True)
                        ds.status = "audited" if result.passed else "audit_failed"
                        fp = version.fingerprint_sha256
                        previous = db.scalar(select(DatasetAuditRecord).where(
                            DatasetAuditRecord.dataset_id == dataset_id, DatasetAuditRecord.workspace_id == job.workspace_id
                        ).order_by(DatasetAuditRecord.created_at.desc()))
                        prior_details = dict(previous.details_json or {}) if previous else {}
                        db.add(DatasetAuditRecord(
                            workspace_id=job.workspace_id, dataset_id=dataset_id, dataset_fingerprint=fp,
                            status="TESTED_LOCALLY" if result.passed else "BLOCKED",
                            details_json={
                                **prior_details, **result.to_dict(),
                                "source_validation_passed": bool(prior_details.get("source_validation_passed", False)),
                                "preflight_automated_passed": bool(prior_details.get("preflight_automated_passed", False)),
                                "manual_preflight_signed": bool(prior_details.get("manual_preflight_signed", False)),
                            },
                        ))
                        db.commit()
                        output = result.to_dict()
                    else:
                        if ds.status != "audited":
                            raise ValueError("dataset must pass audit before feature extraction")
                        update_job(db, job, progress=0.35, stage="mne_preprocessing")
                        _check_cancel(db, job)
                        annotation_contract = extracted / "neuroconsensus_annotations.tsv"
                        derived_annotation = (version.metadata_json or {}).get("canonical_annotations_path")
                        if annotation_contract.exists():
                            frame, summary = extract_bids_feature_table(extracted)
                            extraction_mode = "labeled"
                        elif derived_annotation and Path(str(derived_annotation)).exists():
                            frame, summary = extract_bids_feature_table(extracted, annotation_path=Path(str(derived_annotation)))
                            extraction_mode = "labeled_derived_annotation_overlay"
                        else:
                            frame, summary = extract_bids_inference_feature_table(extracted)
                            extraction_mode = "unlabeled_inference"
                        update_job(db, job, progress=0.8, stage="persisting_features")
                        _check_cancel(db, job)
                        csv_bytes = rows_to_safe_csv(frame.to_dict(orient="records"))
                        schema_hash = hashlib.sha256("\n".join(frame.columns).encode()).hexdigest()
                        key = f"workspaces/{job.workspace_id}/datasets/{dataset_id}/features/{job.id}.csv"
                        artifact = _persist_artifact(db, storage, job.workspace_id, key, csv_bytes, "text/csv")
                        fs = FeatureSetVersion(workspace_id=job.workspace_id, dataset_id=dataset_id, schema_hash=schema_hash, artifact_id=artifact.id)
                        db.add(fs); db.flush()
                        index_summary = _persist_dataset_index(db, storage, job, dataset_id, frame, extracted)
                        ds.status = "processed"
                        db.commit()
                        output = {
                            "dataset_id": dataset_id, "feature_set_id": fs.id, "artifact_id": artifact.id,
                            "schema_hash": schema_hash, "patients": summary.patients, "seizures": summary.seizures,
                            "rows": summary.bipolar_rows, "excluded_seizures": list(summary.excluded_seizures),
                            "extraction_mode": extraction_mode,
                            "synthetic_substitution": False, **index_summary,
                        }
            elif job.job_type == "model_train":
                dataset_id = job.input_json["dataset_id"]
                frame, _ = _load_feature_frame(db, storage, job.workspace_id, dataset_id)
                update_job(db, job, progress=0.25, stage="patient_exclusive_validation")
                _check_cancel(db, job)
                trained = train_study_model(
                    frame,
                    target=job.input_json["target"],
                    label_mode=job.input_json["label_mode"],
                    algorithm=job.input_json["algorithm"],
                    feature_mode=job.input_json.get("feature_mode", "signal"),
                )
                update_job(db, job, progress=0.82, stage="persisting_model")
                _check_cancel(db, job)
                with tempfile.NamedTemporaryFile(suffix=".joblib") as tf:
                    joblib.dump(trained, tf.name)
                    model_bytes = Path(tf.name).read_bytes()
                key = f"workspaces/{job.workspace_id}/models/{job.id}.joblib"
                artifact = _persist_artifact(db, storage, job.workspace_id, key, model_bytes, "application/octet-stream")
                model = ModelVersion(
                    workspace_id=job.workspace_id, dataset_id=dataset_id,
                    name=f"{trained.target}-{trained.label_mode}-{trained.algorithm}",
                    target=trained.target,
                    algorithm=trained.algorithm,
                    feature_schema_hash=trained.feature_schema_hash,
                    preprocessing_version=trained.preprocessing_version,
                    validated=True,
                    metrics_json={**trained.metrics, "feature_mode": trained.feature_mode, "calibration_methods": trained.calibration_methods, "validation": "patient-exclusive outer predictions"},
                    artifact_id=artifact.id,
                )
                db.add(model); db.flush()
                calibration = CalibrationVersion(
                    workspace_id=job.workspace_id, model_id=model.id,
                    method=trained.calibrator.method,
                    metrics_json={
                        "selected_from_patient_exclusive_oof": True,
                        "outer_fold_methods": trained.calibration_methods,
                    },
                )
                db.add(calibration); db.commit()
                output = {"model_id": model.id, "artifact_id": artifact.id, "calibration_version_id": calibration.id, "validated": True, "metrics": trained.metrics, "feature_schema_hash": trained.feature_schema_hash, "preprocessing_version": trained.preprocessing_version}
            elif job.job_type == "prediction":
                dataset_id = job.input_json["dataset_id"]
                model_id = job.input_json["model_id"]
                frame, _ = _load_feature_frame(db, storage, job.workspace_id, dataset_id)
                model_meta = db.scalar(select(ModelVersion).where(ModelVersion.id == model_id, ModelVersion.workspace_id == job.workspace_id))
                if not model_meta or not model_meta.validated or not model_meta.artifact_id:
                    raise ValueError("validated model artifact is required")
                artifact = db.scalar(select(Artifact).where(Artifact.id == model_meta.artifact_id, Artifact.workspace_id == job.workspace_id))
                if not artifact:
                    raise ValueError("model artifact is missing")
                with tempfile.NamedTemporaryFile(suffix=".joblib") as tf:
                    Path(tf.name).write_bytes(storage.get_bytes(artifact.storage_key))
                    trained = joblib.load(tf.name)
                update_job(db, job, progress=0.6, stage="model_inference")
                _check_cancel(db, job)
                diagnostics = prediction_diagnostics(trained, frame)
                outputs = []
                target = trained.target
                source_rows = frame.to_dict(orient="records")
                for rec, diag in zip(source_rows, diagnostics.to_dict(orient="records"), strict=True):
                    observed_key = f"observed_{target}_ambiguity"
                    n_key = f"n_{target}_annotators"
                    row = {
                        "patient_id": rec.get("patient_id"),
                        "seizure_id": rec.get("seizure_id"),
                        "seizure_type": rec.get("seizure_type", "unknown"),
                        "electrode_id": rec.get("electrode_id"),
                        f"{target}_consensus_probability": diag.pop("probability"),
                        **diag,
                    }
                    n_observed = int(rec.get(n_key, 0) or 0)
                    if n_observed > 0 and pd.notna(rec.get(observed_key)):
                        row["observed_clinical_ambiguity"] = float(rec[observed_key])
                        row[f"{target}_expert_vote_proportion"] = float(rec[f"{target}_soft"])
                        row[f"{target}_votes"] = int(rec[f"{target}_votes"])
                        row[f"n_{target}_annotators"] = n_observed
                        raw_labels = rec.get(f"{target}_annotator_labels_json")
                        if isinstance(raw_labels, str) and raw_labels:
                            row["individual_expert_labels"] = json.loads(raw_labels)
                    outputs.append(row)

                # Case-level electrode sufficiency is evaluated after row-level quality/OOD checks.
                for seizure_id in {str(row["seizure_id"]) for row in outputs}:
                    case_rows = [row for row in outputs if str(row["seizure_id"]) == seizure_id]
                    usable = [row for row in case_rows if not row["abstained"]]
                    if len(usable) < 3:
                        for row in case_rows:
                            code = "INSUFFICIENT_USABLE_CHANNELS"
                            if code not in row["abstention_reasons"]:
                                row["abstention_reasons"].append(code)
                                row["abstained"] = True

                reason_union = sorted({reason for row in outputs for reason in row["abstention_reasons"]})
                prediction = Prediction(
                    workspace_id=job.workspace_id, model_id=model_id, dataset_id=dataset_id,
                    output_json={
                        "target": target,
                        "estimand": "probability a randomly selected expert labels the contact under the modeled annotation protocol",
                        "not_biological_ground_truth": True,
                        "methodological_instability_available": any(row["methodological_instability"] is not None for row in outputs),
                        "rows": outputs,
                    },
                    abstained=any(row["abstained"] for row in outputs),
                    abstention_reasons=reason_union,
                )
                db.add(prediction); db.flush()
                import numpy as np
                component_specs = {
                    "predicted_clinical_ambiguity": [row["predicted_clinical_ambiguity"] for row in outputs],
                    "epistemic_uncertainty": [row["epistemic_uncertainty"] for row in outputs],
                    "ood_score": [row["ood_score"] for row in outputs],
                    "signal_quality_uncertainty": [1.0 - row["signal_quality"] for row in outputs if row["signal_quality"] is not None],
                    "methodological_instability": [row["methodological_instability"] for row in outputs if row["methodological_instability"] is not None],
                }
                observed = [row["observed_clinical_ambiguity"] for row in outputs if "observed_clinical_ambiguity" in row]
                if observed:
                    component_specs["observed_clinical_ambiguity"] = observed
                for component_type, values in component_specs.items():
                    if not values:
                        continue
                    db.add(
                        UncertaintyComponent(
                            workspace_id=job.workspace_id, prediction_id=prediction.id,
                            component_type=component_type, value=float(np.mean(values)),
                            details_json={"row_count": len(values), "aggregation": "mean; row-level values retained in prediction output"},
                        )
                    )
                db.commit()
                output = {
                    "prediction_id": prediction.id, "rows": len(outputs),
                    "abstained": prediction.abstained, "abstention_reasons": reason_union,
                }
            elif job.job_type == "report_generation":
                prediction_id = job.input_json["prediction_id"]
                prediction = db.scalar(
                    select(Prediction).where(
                        Prediction.id == prediction_id, Prediction.workspace_id == job.workspace_id
                    )
                )
                if not prediction:
                    raise ValueError("prediction not found")
                model = db.scalar(
                    select(ModelVersion).where(
                        ModelVersion.id == prediction.model_id, ModelVersion.workspace_id == job.workspace_id
                    )
                )
                version = _latest_dataset_version(db, job.workspace_id, prediction.dataset_id)
                if not model or not version or not version.fingerprint_sha256:
                    raise ValueError("report provenance is incomplete")
                reviews = db.scalars(
                    select(ReviewDisposition).where(
                        ReviewDisposition.prediction_id == prediction.id,
                        ReviewDisposition.workspace_id == job.workspace_id,
                    ).order_by(ReviewDisposition.created_at)
                ).all()
                rows = list(prediction.output_json.get("rows", []))
                limitations = [
                    "Expert consensus is not biological ground truth.",
                    "Electrode implantation creates spatial sampling bias.",
                    "The intended cohort is small and predictions may have substantial calibration uncertainty.",
                    "Seizure-onset contacts are severely class imbalanced.",
                    "The study is retrospective.",
                    "Performance can depend on center, recording device, and acquisition protocol.",
                    "Stimulation-induced and spontaneous seizures may not share the same electrophysiology.",
                    "Spatial analyses are unavailable or incomplete when valid aligned coordinates are absent.",
                    "Reasonable preprocessing choices can change predictions; methodological instability is reported separately when estimable.",
                    "External and prospective validation are required.",
                    "NeuroConsensus does not diagnose epilepsy, identify biological ground truth, or recommend surgery.",
                ]
                summary = {
                    "prediction_id": prediction.id,
                    "dataset_id": prediction.dataset_id,
                    "model_id": model.id,
                    "model_target": model.target,
                    "model_algorithm": model.algorithm,
                    "model_metrics": model.metrics_json,
                    "abstained": prediction.abstained,
                    "abstention_reasons": prediction.abstention_reasons,
                    "row_count": len(rows),
                    "dataset_fingerprint": version.fingerprint_sha256,
                    "research_use_only": True,
                }
                receipt = AnalysisReceipt(
                    dataset_fingerprint=version.fingerprint_sha256,
                    config_sha256=stable_config_hash({
                        "target": model.target, "algorithm": model.algorithm,
                        "preprocessing_version": model.preprocessing_version,
                    }),
                    model_version=model.id, code_version=__version__, seed=43,
                    feature_schema=model.feature_schema_hash,
                )
                csv_bytes = rows_to_safe_csv(rows)
                json_bytes = json.dumps({"summary": summary, "prediction": prediction.output_json, "limitations": limitations}, indent=2, sort_keys=True).encode()
                html_bytes = reproducible_html_report(summary, limitations)
                receipt_bytes = receipt.to_json().encode()
                reviews_bytes = json.dumps([
                    {"reviewer": r.reviewer_subject, "disposition": r.disposition, "rationale": r.rationale, "seizure_id": r.seizure_id, "electrode_id": r.electrode_id, "created_at": r.created_at.isoformat()}
                    for r in reviews
                ], indent=2).encode()
                update_job(db, job, progress=0.7, stage="persisting_report_artifacts")
                _check_cancel(db, job)
                prefix = f"workspaces/{job.workspace_id}/reports/{job.id}"
                artifacts = {}
                for name, payload, media in (
                    ("predictions.csv", csv_bytes, "text/csv"),
                    ("report.json", json_bytes, "application/json"),
                    ("report.html", html_bytes, "text/html"),
                    ("analysis-receipt.json", receipt_bytes, "application/json"),
                    ("reviewer-dispositions.json", reviews_bytes, "application/json"),
                ):
                    a = _persist_artifact(db, storage, job.workspace_id, f"{prefix}/{name}", payload, media)
                    artifacts[name] = a.id
                bundle_buf = io.BytesIO()
                with zipfile.ZipFile(bundle_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("predictions.csv", csv_bytes)
                    zf.writestr("report.json", json_bytes)
                    zf.writestr("report.html", html_bytes)
                    zf.writestr("analysis-receipt.json", receipt_bytes)
                    zf.writestr("reviewer-dispositions.json", reviews_bytes)
                bundle = _persist_artifact(
                    db, storage, job.workspace_id, f"{prefix}/reproducibility-package.zip",
                    bundle_buf.getvalue(), "application/zip"
                )
                artifacts["reproducibility-package.zip"] = bundle.id
                report = Report(
                    workspace_id=job.workspace_id, report_type="reproducible-analysis",
                    artifact_id=artifacts["report.html"],
                    metadata_json={"prediction_id": prediction.id, "artifacts": artifacts, "limitations": limitations},
                )
                db.add(report); db.commit()
                output = {"report_id": report.id, "artifacts": artifacts}
            else:
                raise ValueError(f"unsupported durable job type: {job.job_type}")
            update_job(db, job, state="succeeded", progress=1.0, stage="persisted", result_json=output)
            return output
        except InterruptedError:
            # _check_cancel has already persisted the terminal cancelled state.
            return {"state": "cancelled"}
        except Exception as exc:
            # A failed flush leaves SQLAlchemy in a pending-rollback state. Roll back the
            # scientific transaction before persisting the durable failure record so the
            # original exception is not masked by PendingRollbackError.
            db.rollback()
            failed_job = db.scalar(select(Job).where(Job.id == job_id))
            if failed_job is not None:
                if failed_job.job_type == "r1_source_acquire":
                    acquisition_id = (failed_job.input_json or {}).get("acquisition_id")
                    if acquisition_id:
                        acq = db.scalar(select(Acquisition).where(Acquisition.id == acquisition_id, Acquisition.workspace_id == failed_job.workspace_id))
                        if acq is not None:
                            acq.state = "failed"
                            acq.error_code = exc.__class__.__name__.upper()
                            acq.details_json = {**(acq.details_json or {}), "error": str(exc)}
                            db.commit()
                update_job(db, failed_job, state="failed", stage="failed", error_code=exc.__class__.__name__.upper(), error_message=str(exc))
            raise


if celery_app is not None:
    @celery_app.task(bind=True, autoretry_for=(OSError,), retry_backoff=True, retry_kwargs={"max_retries": 3})
    def execute_job(self, job_id: str) -> dict:
        return run_job_inline(job_id)
else:
    class _UnavailableCeleryTask:
        def delay(self, job_id: str):
            raise RuntimeError("Celery is required when JOB_EXECUTION_MODE=celery")

        def __call__(self, job_id: str):
            return run_job_inline(job_id)

    execute_job = _UnavailableCeleryTask()
