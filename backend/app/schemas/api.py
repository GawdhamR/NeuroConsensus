from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    source_type: Literal["upload", "pennsieve", "managed"] = "upload"
    deidentified_attested: bool


class UploadInitiate(BaseModel):
    dataset_id: str
    filename: str = Field(min_length=1, max_length=255)
    content_type: str
    size_bytes: int = Field(gt=0)


class UploadComplete(BaseModel):
    sha256: str = Field(min_length=64, max_length=64)


class JobRequest(BaseModel):
    idempotency_key: str = Field(min_length=8, max_length=200)




class PennsieveImportRequest(JobRequest):
    discover_dataset_id: int = Field(gt=0)
    version_id: int = Field(gt=0)
    license_attested: bool

class ModelTrainRequest(JobRequest):
    dataset_id: str
    target: Literal["onset", "spread"]
    label_mode: Literal["majority", "soft"]
    algorithm: Literal["elastic_net", "boosted_tree"] = "elastic_net"
    feature_mode: Literal["signal", "signal_geometry", "signal_connectivity", "signal_geometry_connectivity"] = "signal"


class PredictionRequest(JobRequest):
    dataset_id: str
    model_id: str
    seizure_id: str | None = None
    feature_schema_hash: str
    preprocessing_version: str


class ReviewRequest(BaseModel):
    disposition: Literal["accept", "reject", "uncertain", "needs_additional_review", "exclude_artifact"]
    rationale: str | None = Field(default=None, max_length=4000)
    seizure_id: str | None = Field(default=None, max_length=255)
    electrode_id: str | None = Field(default=None, max_length=255)


class ReportGenerateRequest(JobRequest):
    prediction_id: str


class DataSourceAcquireRequest(JobRequest):
    version: str | None = Field(default=None, max_length=80)
    license_attested: bool = False
    max_bytes: int | None = Field(default=None, gt=0)


class PrimaryStudyRequest(JobRequest):
    dataset_id: str
    dataset_key: Literal["pennsieve-530"] = "pennsieve-530"


class ExternalValidationStudyRequest(JobRequest):
    source_dataset_id: str
    target_dataset_id: str
    source_dataset_key: str = Field(min_length=1, max_length=120)
    target_dataset_key: str = Field(min_length=1, max_length=120)
    target_definition: str = Field(min_length=1, max_length=2000)
    model_profile: str = Field(default="NC-ONSET-CROSSCOHORT-CORE", min_length=1, max_length=120)


class DatasetEvidenceJobRequest(JobRequest):
    pass


class PreflightSignoffRequest(BaseModel):
    patient_id: str = Field(min_length=1, max_length=255)
    preflight_report_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    disposition: Literal["PASS", "FAIL"]
    rationale: str = Field(min_length=1, max_length=4000)
    confirm_trace: bool = False
    confirm_montage: bool = False
    confirm_timing: bool = False
    confirm_artifacts: bool = False
    confirm_coordinates: bool = False


class LeaveOneDatasetOutStudyRequest(JobRequest):
    dataset_ids: list[str] = Field(min_length=2)
    dataset_keys: list[str] = Field(min_length=2)
