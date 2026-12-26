from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from neuroconsensus.data_sources.manifests import read_manifest, require_verified_manifest
from neuroconsensus.data_sources.nemar import acquire_nemar_mirror
from neuroconsensus.data_sources.openneuro import acquire_openneuro
from neuroconsensus.data_sources.pennsieve import (
    acquire_pennsieve,
    acquire_pennsieve_rehydrated_s3,
    acquire_pennsieve_versioned_objects,
)
from neuroconsensus.data_sources.registry import DataSourceRegistry, load_registry


@dataclass(frozen=True)
class AcquisitionSummary:
    dataset_key: str
    version: str
    provider: str
    root: Path
    manifest_path: Path
    provenance_path: Path
    dataset_fingerprint: str
    files: int
    bytes: int

    def to_dict(self) -> dict:
        return {
            "dataset_key": self.dataset_key,
            "version": self.version,
            "provider": self.provider,
            "root": str(self.root),
            "manifest_path": str(self.manifest_path),
            "provenance_path": str(self.provenance_path),
            "dataset_fingerprint": self.dataset_fingerprint,
            "files": self.files,
            "bytes": self.bytes,
        }


def acquisition_root(data_root: Path, dataset_key: str, version: str) -> Path:
    safe_version = version.replace("/", "_")
    return Path(data_root) / "raw" / dataset_key / f"v{safe_version.lstrip('v')}"


def acquire_registered_source(
    dataset_key: str,
    *,
    data_root: Path = Path("data"),
    registry: DataSourceRegistry | None = None,
    requested_version: str | None = None,
    license_attested: bool,
    max_bytes: int | None = None,
    cancel=None,
    on_progress=None,
    pennsieve_s3_uri: str | None = None,
    pennsieve_versioned_objects: bool = False,
    use_nemar_mirror: bool = False,
) -> AcquisitionSummary:
    registry = registry or load_registry()
    entry = registry.get(dataset_key)
    version = entry.assert_version(requested_version)
    if entry.provider == "epilepsy_science":
        raise ValueError(
            "PennEPI is a collection adapter. Acquire an individually pinned case from "
            "configs/datasets/pennepi-cases.yaml rather than treating the collection as one dataset."
        )
    root = acquisition_root(data_root, dataset_key, version)
    if pennsieve_s3_uri and pennsieve_versioned_objects:
        raise ValueError("--s3-uri and --versioned-objects are mutually exclusive")
    if (root / "manifest.json").exists():
        manifest = read_manifest(root / "manifest.json")
        require_verified_manifest(root / "source", manifest)
    else:
        if root.exists() and any(root.iterdir()) and not (
            entry.provider == "pennsieve" and pennsieve_versioned_objects
            and (root / ".versioned-objects-state.json").is_file()
        ):
            raise FileExistsError(
                f"partial acquisition directory exists without a completed manifest: {root}. "
                "Resolve or remove it explicitly; raw data are never overwritten."
            )
        if entry.provider == "pennsieve":
            if pennsieve_versioned_objects:
                result = acquire_pennsieve_versioned_objects(
                    dataset_key=dataset_key, entry=entry, destination=root,
                    importer_schema_version=registry.importer_schema_version,
                    license_attested=license_attested, max_bytes=max_bytes,
                    cancel=cancel, on_progress=on_progress,
                )
            elif pennsieve_s3_uri:
                result = acquire_pennsieve_rehydrated_s3(
                    dataset_key=dataset_key, entry=entry, destination=root,
                    importer_schema_version=registry.importer_schema_version,
                    license_attested=license_attested, s3_uri=pennsieve_s3_uri,
                )
            else:
                result = acquire_pennsieve(
                    dataset_key=dataset_key,
                    entry=entry,
                    destination=root,
                    importer_schema_version=registry.importer_schema_version,
                    license_attested=license_attested,
                    max_bytes=max_bytes,
                    cancel=cancel,
                    on_progress=on_progress,
                )
            manifest = result.manifest
        elif entry.provider == "openneuro":
            if use_nemar_mirror:
                result = acquire_nemar_mirror(
                    dataset_key=dataset_key,
                    entry=entry,
                    destination=root,
                    importer_schema_version=registry.importer_schema_version,
                    license_attested=license_attested,
                    max_bytes=max_bytes,
                    cancel=cancel,
                    on_progress=on_progress,
                )
            else:
                result = acquire_openneuro(
                    dataset_key=dataset_key,
                    entry=entry,
                    destination=root,
                    importer_schema_version=registry.importer_schema_version,
                    license_attested=license_attested,
                )
            manifest = result.manifest
        else:
            raise ValueError(f"unsupported acquisition provider: {entry.provider}")
    return AcquisitionSummary(
        dataset_key,
        version,
        entry.provider,
        root,
        root / "manifest.json",
        root / "provenance.json",
        manifest.fingerprint(),
        len(manifest.files),
        sum(f.bytes for f in manifest.files),
    )


def verify_registered_source(
    dataset_key: str,
    *,
    data_root: Path = Path("data"),
    registry: DataSourceRegistry | None = None,
) -> dict:
    registry = registry or load_registry()
    entry = registry.get(dataset_key)
    root = acquisition_root(data_root, dataset_key, entry.pinned_version)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return {
            "passed": False,
            "dataset_key": dataset_key,
            "status": "NOT_ACQUIRED",
            "root": str(root),
        }
    manifest = read_manifest(manifest_path)
    result = require_verified_manifest(root / "source", manifest)
    provenance = {}
    if (root / "provenance.json").exists():
        provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    result.update(
        {
            "dataset_key": dataset_key,
            "pinned_version": entry.pinned_version,
            "license": entry.license,
            "provenance": provenance,
        }
    )
    return result
