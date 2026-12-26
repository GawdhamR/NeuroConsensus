from __future__ import annotations

from pathlib import Path
from datetime import date
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from neuroconsensus.data_sources.base import CompletionStatus, VersionMismatch


class DatasetSourceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_name: str
    provider: Literal["pennsieve", "openneuro", "epilepsy_science", "nemar"]
    provider_dataset_id: str
    canonical_url: HttpUrl
    doi: str | None = None
    pinned_version: str
    license: str
    intended_role: str
    modality: str
    expected_bids: bool | None = None
    expected_annotations: str
    expected_coordinates: str
    source_publication: str | None = None
    access_method: str
    redistribution_allowed: bool | None = None
    commercial_use_allowed: bool | None = None
    requires_account: bool
    requires_dua: bool
    verified_at: str | date | None = None
    completion_status: CompletionStatus = CompletionStatus.SCAFFOLDED
    compatibility_class: str = "NOT_COMPATIBLE"
    observed_latest_version: str | None = None
    source_drift_note: str | None = None
    protocol_pin_reason: str | None = None
    primary_task_compatibility: str = "UNRESOLVED"
    supported_model_profiles: list[str] = Field(default_factory=list)
    overlap_risk: str = "UNASSESSED"
    requires_overlap_resolution: bool = False
    source_notes: list[str] = Field(default_factory=list)
    verification_sources: list[str] = Field(default_factory=list)
    nemar_accession: str | None = None
    nemar_version: str | None = None
    nemar_doi: str | None = None
    nemar_source_openneuro_version: str | None = None
    nemar_archive_url: str | None = None

    @model_validator(mode="after")
    def version_drift_is_explicit(self) -> "DatasetSourceEntry":
        if self.observed_latest_version and self.observed_latest_version != self.pinned_version:
            if not self.source_drift_note:
                raise ValueError("source_drift_note is required when observed latest differs from pin")
        return self

    def assert_version(self, requested: str | None) -> str:
        version = requested or self.pinned_version
        if version != self.pinned_version:
            raise VersionMismatch(
                f"{self.provider_dataset_id} is frozen at {self.pinned_version}; requested {version}. "
                "Create a dated protocol amendment and update registry.yaml before using another version."
            )
        return version


class RegistryDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    registry_version: int = Field(ge=1)
    importer_schema_version: str
    datasets: dict[str, DatasetSourceEntry]


class DataSourceRegistry:
    def __init__(self, document: RegistryDocument, source_path: Path) -> None:
        self.document = document
        self.source_path = source_path

    def keys(self) -> list[str]:
        return sorted(self.document.datasets)

    def get(self, key: str) -> DatasetSourceEntry:
        try:
            return self.document.datasets[key]
        except KeyError as exc:
            raise KeyError(f"unknown dataset source: {key}") from exc

    @property
    def importer_schema_version(self) -> str:
        return self.document.importer_schema_version

    def public_dict(self) -> dict:
        return {
            "registry_version": self.document.registry_version,
            "importer_schema_version": self.document.importer_schema_version,
            "datasets": {
                key: entry.model_dump(mode="json") for key, entry in self.document.datasets.items()
            },
        }


def default_registry_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "datasets" / "registry.yaml"


def load_registry(path: Path | None = None) -> DataSourceRegistry:
    source = Path(path) if path else default_registry_path()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    document = RegistryDocument.model_validate(raw)
    return DataSourceRegistry(document, source)
