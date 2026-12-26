from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from neuroconsensus.data_sources.manifests import DatasetManifest
from neuroconsensus.data_sources.registry import DatasetSourceEntry


def provenance_record(
    *,
    dataset_key: str,
    entry: DatasetSourceEntry,
    manifest: DatasetManifest,
    acquisition_method: str,
    extra: dict | None = None,
) -> dict:
    return {
        "provenance_version": 1,
        "dataset_key": dataset_key,
        "canonical_name": entry.canonical_name,
        "provider": entry.provider,
        "provider_dataset_id": entry.provider_dataset_id,
        "canonical_url": str(entry.canonical_url),
        "doi": entry.doi,
        "pinned_version": entry.pinned_version,
        "observed_latest_version": entry.observed_latest_version,
        "license": entry.license,
        "acquisition_method": acquisition_method,
        "dataset_fingerprint": manifest.fingerprint(),
        "manifest_generated_at": manifest.generated_at,
        "recorded_at": datetime.now(UTC).isoformat(),
        "source_drift_note": entry.source_drift_note,
        **(extra or {}),
    }


def write_provenance(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
