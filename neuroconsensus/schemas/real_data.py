from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CanonicalBase(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: Literal["r1"] = "r1"
    source_dataset: str
    source_row_provenance: str | None = None


class CanonicalPatient(CanonicalBase):
    internal_id: str
    source_patient_id: str
    institution: str | None = None
    age_years: float | None = None
    sex: str | None = None
    clinical_metadata_available: bool = False
    outcome_available: bool = False


class CanonicalRecording(CanonicalBase):
    patient_id: str
    source_file: str
    acquisition_system: str | None = None
    sampling_frequency_hz: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    channel_count: int = Field(gt=0)
    reference: str | None = None
    recording_type: str
    seizure_id: str | None = None


class CanonicalSeizure(CanonicalBase):
    patient_id: str
    seizure_id: str
    seizure_type: str | None = None
    induction: Literal["spontaneous", "stimulation", "unknown"] = "unknown"
    source_ueo_s: float | None = None
    consensus_ueo_s: float | None = None
    onset_s: float | None = None
    offset_s: float | None = None
    data_completeness: str = "unknown"


class CanonicalContact(CanonicalBase):
    patient_id: str
    contact_name: str
    shaft: str | None = None
    numeric_position: int | None = None
    contact_type: str = "unknown"
    status: str = "unknown"
    x: float | None = None
    y: float | None = None
    z: float | None = None
    coordinate_system: str | None = None
    anatomical_label: str | None = None


class CanonicalBipolarChannel(CanonicalBase):
    patient_id: str
    first_contact: str
    second_contact: str
    generated_name: str
    shaft: str
    validity_rule: str
    mapping_provenance: str


class CanonicalAnnotationSet(CanonicalBase):
    annotation_protocol: str
    expert_count: int | None = Field(default=None, ge=1)
    label_type: str


class CanonicalIndividualAnnotation(CanonicalBase):
    annotation_set_id: str
    annotator_pseudonym: str
    seizure_id: str
    channel_name: str
    ueo_s: float | None = None
    onset: bool | None = None
    spread: bool | None = None
    uncertainty: float | None = None
