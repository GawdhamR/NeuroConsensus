from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, HttpUrl

from neuroconsensus.data_sources.pennsieve import fetch_public_version_assets, fetch_public_version_metadata
from neuroconsensus.data_sources.resource_audit import classify_assets, flatten_assets


class PennEPICase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pennepi_id: str
    pennsieve_dataset_id: int
    version: str
    doi: str
    canonical_url: HttpUrl
    license: str
    source_reported_file_count: int | None = None
    source_reported_size_gb: float | None = None
    completion_status: str = "NOT_STARTED"


class PennEPICaseRegistry(BaseModel):
    cases: list[PennEPICase]


@dataclass(frozen=True)
class PennEPIMetadataInspection:
    case: PennEPICase
    metadata: dict[str, Any]
    asset_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pennepi_id": self.case.pennepi_id,
            "pennsieve_dataset_id": self.case.pennsieve_dataset_id,
            "version": self.case.version,
            "doi": self.case.doi,
            "license": self.case.license,
            "canonical_url": str(self.case.canonical_url),
            "source_reported_file_count": self.case.source_reported_file_count,
            "source_reported_size_gb": self.case.source_reported_size_gb,
            "metadata": self.metadata,
            "asset_summary": self.asset_summary,
            "status": "METADATA_INGESTED",
            "scientific_analysis_status": "NOT_PERFORMED",
        }


def default_case_registry_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "datasets" / "pennepi-cases.yaml"


def load_pennepi_cases(path: Path | None = None) -> PennEPICaseRegistry:
    source = Path(path) if path else default_case_registry_path()
    return PennEPICaseRegistry.model_validate(yaml.safe_load(source.read_text(encoding="utf-8")))


def get_pennepi_case(pennepi_id: str, path: Path | None = None) -> PennEPICase:
    registry = load_pennepi_cases(path)
    for case in registry.cases:
        if case.pennepi_id == pennepi_id:
            return case
    raise KeyError(f"unknown pinned PennEPI case: {pennepi_id}")


def inspect_pennepi_case(pennepi_id: str, *, registry_path: Path | None = None) -> PennEPIMetadataInspection:
    case = get_pennepi_case(pennepi_id, registry_path)
    metadata = fetch_public_version_metadata(case.pennsieve_dataset_id, case.version)
    assets_payload = fetch_public_version_assets(case.pennsieve_dataset_id, case.version)
    assets = flatten_assets(assets_payload)
    summary = classify_assets(assets)
    summary.update({
        "asset_paths": [a.path for a in assets],
        "asset_bytes_known": sum(a.size_bytes or 0 for a in assets),
        "raw_ieeg_candidate_count": summary["raw_signal_asset_count"],
    })
    return PennEPIMetadataInspection(case, metadata, summary)


def demonstrate_pennepi_metadata(
    output_dir: Path,
    *,
    case_ids: list[str] | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    registry = load_pennepi_cases(registry_path)
    selected = case_ids or [case.pennepi_id for case in registry.cases]
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for case_id in selected:
        try:
            inspection = inspect_pennepi_case(case_id, registry_path=registry_path)
            payload = inspection.to_dict()
            (output_dir / f"{case_id}.metadata.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
            results.append(payload)
        except Exception as exc:
            failures.append({"pennepi_id": case_id, "error_type": exc.__class__.__name__, "error": str(exc)})
    summary = {
        "requested_cases": selected,
        "metadata_ingested": len(results),
        "required_minimum": 3,
        "metadata_acceptance_passed": len(results) >= 3,
        "full_raw_ieeg_processing_status": "NOT_PERFORMED",
        "results": results,
        "failures": failures,
    }
    (output_dir / "metadata-demonstration.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def acquire_pennepi_ieeg_subset(
    pennepi_id: str,
    *,
    s3_uri: str,
    destination: Path,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Selectively sync raw iEEG + required BIDS sidecars using Pennsieve requester-pays S3.

    The S3 URI must be copied from the pinned case's Pennsieve Discover "Get Dataset" workflow.
    NeuroConsensus deliberately does not guess public bucket paths or silently substitute versions.
    """
    import shutil
    import subprocess

    case = get_pennepi_case(pennepi_id, registry_path)
    aws = shutil.which("aws")
    if not aws:
        raise RuntimeError("AWS CLI is required for PennEPI requester-pays selective transfer")
    if not s3_uri.startswith("s3://"):
        raise ValueError("s3_uri must be an explicit s3:// URI from Pennsieve Discover")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"immutable PennEPI destination already contains files: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    includes = [
        "*.edf", "*.bdf", "*.vhdr", "*.eeg", "*.set", "*.fif", "*.nwb",
        "*channels.tsv", "*events.tsv", "*electrodes.tsv", "*coordsystem.json",
        "*ieeg.json", "participants.tsv", "participants.json", "dataset_description.json", "README*", "CHANGES*",
    ]
    argv = [aws, "s3", "sync", s3_uri, str(destination), "--request-payer", "requester", "--exclude", "*"]
    for pattern in includes:
        argv.extend(["--include", pattern])
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"PennEPI S3 selective transfer failed ({proc.returncode}): {proc.stderr[-2000:]}")
    from neuroconsensus.data_sources.manifests import build_manifest, write_manifest
    manifest = build_manifest(
        destination,
        source_identifier=pennepi_id,
        source_version=case.version,
        importer_schema_version="r1.1-pennepi",
        source_uri_prefix=s3_uri,
    )
    write_manifest(manifest, destination.parent / "manifest.json")
    payload = {
        "pennepi_id": pennepi_id,
        "dataset_id": case.pennsieve_dataset_id,
        "version": case.version,
        "doi": case.doi,
        "license": case.license,
        "s3_uri": s3_uri,
        "files": len(manifest.files),
        "bytes": sum(item.bytes for item in manifest.files),
        "dataset_fingerprint": manifest.fingerprint(),
        "scope": "SELECTIVE_RAW_IEEG_AND_REQUIRED_BIDS_SIDECARS",
        "scientific_analysis_status": "NOT_YET_PROCESSED",
    }
    (destination.parent / "provenance.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload
