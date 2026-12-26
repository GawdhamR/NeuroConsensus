from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base, IdMixin, TimestampMixin


class Workspace(Base, IdMixin, TimestampMixin):
    __tablename__ = "workspaces"
    name: Mapped[str] = mapped_column(String(200), nullable=False)


class User(Base, IdMixin, TimestampMixin):
    __tablename__ = "users"
    subject: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    email: Mapped[str | None] = mapped_column(String(320))
    display_name: Mapped[str | None] = mapped_column(String(255))


class Membership(Base, IdMixin, TimestampMixin):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id", name="uq_membership"),)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)


class Dataset(Base, IdMixin, TimestampMixin):
    __tablename__ = "datasets"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="created", nullable=False)
    deidentified_attested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    current_version_id: Mapped[str | None] = mapped_column(String(36))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetVersion(Base, IdMixin, TimestampMixin):
    __tablename__ = "dataset_versions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    fingerprint_sha256: Mapped[str | None] = mapped_column(String(64))
    storage_key: Mapped[str | None] = mapped_column(String(1024))
    importer_version: Mapped[str] = mapped_column(String(50), default="1.1.0")
    schema_version: Mapped[str] = mapped_column(String(50), default="1")
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Upload(Base, IdMixin, TimestampMixin):
    __tablename__ = "uploads"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(255), nullable=False)
    expected_size: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(40), default="initiated")
    malware_scan_status: Mapped[str] = mapped_column(String(40), default="not_scanned", nullable=False)


class Patient(Base, IdMixin, TimestampMixin):
    __tablename__ = "patients"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    research_id: Mapped[str] = mapped_column(String(255), nullable=False)


class Seizure(Base, IdMixin, TimestampMixin):
    __tablename__ = "seizures"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    patient_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    research_id: Mapped[str] = mapped_column(String(255), nullable=False)
    seizure_type: Mapped[str | None] = mapped_column(String(100))
    onset_s: Mapped[float | None] = mapped_column(Float)
    spread_s: Mapped[float | None] = mapped_column(Float)
    sampling_frequency_hz: Mapped[float | None] = mapped_column(Float)
    source_recording: Mapped[str | None] = mapped_column(String(1024))
    waveform_artifact_id: Mapped[str | None] = mapped_column(String(36))
    preview_start_s: Mapped[float | None] = mapped_column(Float)
    preview_end_s: Mapped[float | None] = mapped_column(Float)


class Channel(Base, IdMixin, TimestampMixin):
    __tablename__ = "channels"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    seizure_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="good")
    x_mm: Mapped[float | None] = mapped_column(Float)
    y_mm: Mapped[float | None] = mapped_column(Float)
    z_mm: Mapped[float | None] = mapped_column(Float)


class AnnotationSet(Base, IdMixin, TimestampMixin):
    __tablename__ = "annotation_sets"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(50), nullable=False)


class AnnotatorDecision(Base, IdMixin, TimestampMixin):
    __tablename__ = "annotator_decisions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    annotation_set_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    seizure_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    channel_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    annotator_code: Mapped[str] = mapped_column(String(100), nullable=False)
    onset: Mapped[bool | None] = mapped_column(Boolean)
    spread: Mapped[bool | None] = mapped_column(Boolean)


class AnalysisConfiguration(Base, IdMixin, TimestampMixin):
    __tablename__ = "analysis_configurations"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(String(36), index=True)
    job_id: Mapped[str | None] = mapped_column(String(36), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    body_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Job(Base, IdMixin, TimestampMixin):
    __tablename__ = "jobs"
    __table_args__ = (UniqueConstraint("workspace_id", "idempotency_key", name="uq_job_idempotency"),)
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    user_subject: Mapped[str] = mapped_column(String(255), nullable=False)
    job_type: Mapped[str] = mapped_column(String(80), nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    stage: Mapped[str] = mapped_column(String(100), default="queued", nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False)
    input_json: Mapped[dict] = mapped_column(JSON, default=dict)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict)
    error_code: Mapped[str | None] = mapped_column(String(100))
    error_message: Mapped[str | None] = mapped_column(Text)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class FeatureSetVersion(Base, IdMixin, TimestampMixin):
    __tablename__ = "feature_set_versions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    schema_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_id: Mapped[str | None] = mapped_column(String(36))


class ModelVersion(Base, IdMixin, TimestampMixin):
    __tablename__ = "model_versions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    target: Mapped[str] = mapped_column(String(40), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(80), nullable=False)
    feature_schema_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    preprocessing_version: Mapped[str] = mapped_column(String(80), nullable=False)
    validated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_id: Mapped[str | None] = mapped_column(String(36))


class CalibrationVersion(Base, IdMixin, TimestampMixin):
    __tablename__ = "calibration_versions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    model_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    method: Mapped[str] = mapped_column(String(40), nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Prediction(Base, IdMixin, TimestampMixin):
    __tablename__ = "predictions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    model_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    seizure_id: Mapped[str | None] = mapped_column(String(36), index=True)
    output_json: Mapped[dict] = mapped_column(JSON, default=dict)
    abstained: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    abstention_reasons: Mapped[list] = mapped_column(JSON, default=list)


class UncertaintyComponent(Base, IdMixin, TimestampMixin):
    __tablename__ = "uncertainty_components"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    prediction_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    component_type: Mapped[str] = mapped_column(String(80), nullable=False)
    value: Mapped[float | None] = mapped_column(Float)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class ReviewDisposition(Base, IdMixin, TimestampMixin):
    __tablename__ = "review_dispositions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    prediction_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    seizure_id: Mapped[str | None] = mapped_column(String(255), index=True)
    electrode_id: Mapped[str | None] = mapped_column(String(255), index=True)
    reviewer_subject: Mapped[str] = mapped_column(String(255), nullable=False)
    disposition: Mapped[str] = mapped_column(String(60), nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text)


class Report(Base, IdMixin, TimestampMixin):
    __tablename__ = "reports"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    report_type: Mapped[str] = mapped_column(String(80), nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(36), nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Artifact(Base, IdMixin, TimestampMixin):
    __tablename__ = "artifacts"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    media_type: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuditEvent(Base, IdMixin):
    __tablename__ = "audit_events"
    workspace_id: Mapped[str | None] = mapped_column(String(36), index=True)
    user_subject: Mapped[str | None] = mapped_column(String(255), index=True)
    event_name: Mapped[str] = mapped_column(String(120), nullable=False)
    target_type: Mapped[str | None] = mapped_column(String(80))
    target_id: Mapped[str | None] = mapped_column(String(36))
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


# R1 real-data source and study control plane ---------------------------------

class DataSource(Base, IdMixin, TimestampMixin):
    __tablename__ = "data_sources"
    __table_args__ = (UniqueConstraint("source_key", name="uq_data_source_key"),)
    source_key: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    provider: Mapped[str] = mapped_column(String(80), nullable=False)
    provider_dataset_id: Mapped[str] = mapped_column(String(120), nullable=False)
    canonical_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    doi: Mapped[str | None] = mapped_column(String(255))
    intended_role: Mapped[str] = mapped_column(String(120), nullable=False)
    registry_metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)


class DataSourceVersion(Base, IdMixin, TimestampMixin):
    __tablename__ = "data_source_versions"
    __table_args__ = (UniqueConstraint("data_source_id", "version", name="uq_data_source_version"),)
    data_source_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(80), nullable=False)
    observed_latest_version: Mapped[str | None] = mapped_column(String(80))
    is_protocol_pin: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    completion_status: Mapped[str] = mapped_column(String(50), default="SCAFFOLDED", nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)


class SourceLicense(Base, IdMixin, TimestampMixin):
    __tablename__ = "source_licenses"
    data_source_version_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    license_id: Mapped[str] = mapped_column(String(120), nullable=False)
    attribution_required: Mapped[bool | None] = mapped_column(Boolean)
    commercial_use_allowed: Mapped[bool | None] = mapped_column(Boolean)
    share_alike_required: Mapped[bool | None] = mapped_column(Boolean)
    redistribution_allowed: Mapped[bool | None] = mapped_column(Boolean)
    derived_redistribution_allowed: Mapped[bool | None] = mapped_column(Boolean)
    model_weight_redistribution_allowed: Mapped[bool | None] = mapped_column(Boolean)
    evidence_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Acquisition(Base, IdMixin, TimestampMixin):
    __tablename__ = "acquisitions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    data_source_version_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(String(36), index=True)
    job_id: Mapped[str | None] = mapped_column(String(36), index=True)
    state: Mapped[str] = mapped_column(String(40), default="queued", nullable=False)
    storage_root: Mapped[str | None] = mapped_column(String(1024))
    bytes_total: Mapped[int | None] = mapped_column(Integer)
    files_total: Mapped[int | None] = mapped_column(Integer)
    manifest_sha256: Mapped[str | None] = mapped_column(String(64))
    dataset_fingerprint: Mapped[str | None] = mapped_column(String(64))
    error_code: Mapped[str | None] = mapped_column(String(120))
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class AcquisitionFile(Base, IdMixin, TimestampMixin):
    __tablename__ = "acquisition_files"
    acquisition_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    relative_path: Mapped[str] = mapped_column(String(2048), nullable=False)
    bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source_uri: Mapped[str | None] = mapped_column(String(2048))
    etag: Mapped[str | None] = mapped_column(String(255))
    local_object_key: Mapped[str | None] = mapped_column(String(2048))


class DatasetFingerprintRecord(Base, IdMixin, TimestampMixin):
    __tablename__ = "dataset_fingerprints"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    data_source_version_id: Mapped[str | None] = mapped_column(String(36), index=True)
    fingerprint_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    importer_schema_version: Mapped[str] = mapped_column(String(80), nullable=False)
    manifest_json: Mapped[dict] = mapped_column(JSON, default=dict)


class DatasetAuditRecord(Base, IdMixin, TimestampMixin):
    __tablename__ = "dataset_audits"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_fingerprint: Mapped[str | None] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    report_artifact_id: Mapped[str | None] = mapped_column(String(36))
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class DatasetCompatibilityRecord(Base, IdMixin, TimestampMixin):
    __tablename__ = "dataset_compatibilities"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    source_key: Mapped[str] = mapped_column(String(120), nullable=False)
    compatibility_class: Mapped[str] = mapped_column(String(80), nullable=False)
    target_definition: Mapped[str | None] = mapped_column(Text)
    warnings_json: Mapped[list] = mapped_column(JSON, default=list)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Cohort(Base, IdMixin, TimestampMixin):
    __tablename__ = "cohorts"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(120), nullable=False)
    frozen: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    definition_json: Mapped[dict] = mapped_column(JSON, default=dict)


class CohortMembership(Base, IdMixin, TimestampMixin):
    __tablename__ = "cohort_memberships"
    __table_args__ = (UniqueConstraint("cohort_id", "dataset_id", "patient_id", name="uq_cohort_membership"),)
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    cohort_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    patient_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    inclusion_status: Mapped[str] = mapped_column(String(40), default="included", nullable=False)
    exclusion_code: Mapped[str | None] = mapped_column(String(120))
    exclusion_reason: Mapped[str | None] = mapped_column(Text)


class PotentialDatasetOverlap(Base, IdMixin, TimestampMixin):
    __tablename__ = "potential_dataset_overlaps"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    source_dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    target_dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False)
    evidence_json: Mapped[dict] = mapped_column(JSON, default=dict)


class StudyDefinition(Base, IdMixin, TimestampMixin):
    __tablename__ = "study_definitions"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    study_type: Mapped[str] = mapped_column(String(100), nullable=False)
    protocol_version: Mapped[str] = mapped_column(String(100), nullable=False)
    frozen: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    definition_json: Mapped[dict] = mapped_column(JSON, default=dict)


class StudyRun(Base, IdMixin, TimestampMixin):
    __tablename__ = "study_runs"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_definition_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    job_id: Mapped[str | None] = mapped_column(String(36), index=True)
    state: Mapped[str] = mapped_column(String(40), default="queued", nullable=False)
    source_dataset_key: Mapped[str | None] = mapped_column(String(120))
    target_dataset_key: Mapped[str | None] = mapped_column(String(120))
    receipt_artifact_id: Mapped[str | None] = mapped_column(String(36))
    result_json: Mapped[dict] = mapped_column(JSON, default=dict)


class FoldAssignment(Base, IdMixin, TimestampMixin):
    __tablename__ = "fold_assignments"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    patient_id: Mapped[str] = mapped_column(String(255), nullable=False)
    outer_fold: Mapped[str] = mapped_column(String(120), nullable=False)
    split: Mapped[str] = mapped_column(String(20), nullable=False)
    assignment_json: Mapped[dict] = mapped_column(JSON, default=dict)


class ExternalValidationRun(Base, IdMixin, TimestampMixin):
    __tablename__ = "external_validation_runs"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    source_dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    target_dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    overlap_status: Mapped[str] = mapped_column(String(50), nullable=False)
    frozen_model_id: Mapped[str | None] = mapped_column(String(36))
    target_definition: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    calibration_shift_json: Mapped[dict] = mapped_column(JSON, default=dict)
    ood_json: Mapped[dict] = mapped_column(JSON, default=dict)
    abstention_json: Mapped[dict] = mapped_column(JSON, default=dict)


class DatasetMetric(Base, IdMixin, TimestampMixin):
    __tablename__ = "dataset_metrics"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(120), nullable=False)
    metric_value: Mapped[float | None] = mapped_column(Float)
    estimable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class PatientMetric(Base, IdMixin, TimestampMixin):
    __tablename__ = "patient_metrics"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    patient_id: Mapped[str] = mapped_column(String(255), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(120), nullable=False)
    metric_value: Mapped[float | None] = mapped_column(Float)
    estimable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class SeizureMetric(Base, IdMixin, TimestampMixin):
    __tablename__ = "seizure_metrics"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    dataset_key: Mapped[str] = mapped_column(String(120), nullable=False)
    patient_id: Mapped[str] = mapped_column(String(255), nullable=False)
    seizure_id: Mapped[str] = mapped_column(String(255), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(120), nullable=False)
    metric_value: Mapped[float | None] = mapped_column(Float)
    estimable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class ProtocolDeviation(Base, IdMixin, TimestampMixin):
    __tablename__ = "protocol_deviations"
    workspace_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    study_definition_id: Mapped[str | None] = mapped_column(String(36), index=True)
    study_run_id: Mapped[str | None] = mapped_column(String(36), index=True)
    deviation_code: Mapped[str] = mapped_column(String(120), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    amendment_reference: Mapped[str | None] = mapped_column(String(1024))
    approved_before_rerun: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
