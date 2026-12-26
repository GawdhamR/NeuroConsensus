from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from neuroconsensus.data_sources.base import LicenseGateError, ResumableDownloader, VersionMismatch, sha256_path
from neuroconsensus.data_sources.manifests import DatasetManifest, build_manifest, write_manifest
from neuroconsensus.data_sources.provenance import provenance_record, write_provenance
from neuroconsensus.data_sources.registry import DatasetSourceEntry
from neuroconsensus.io.safe_archive import safe_extract_zip


@dataclass(frozen=True)
class NemarMirrorRelationship:
    canonical_openneuro_accession: str
    nemar_accession: str
    canonical_version: str
    mirror_version: str | None
    mirror_source_version: str | None = None
    mirror_doi: str | None = None
    provenance_preserved: bool = True

    def assertion(self) -> str:
        return (
            f"{self.nemar_accession} is a mirror/compute gateway for {self.canonical_openneuro_accession}; "
            f"canonical scientific provenance remains OpenNeuro snapshot {self.canonical_version}."
        )

    def require_exact_source_snapshot(self) -> None:
        if not self.mirror_source_version or self.mirror_source_version != self.canonical_version:
            raise VersionMismatch(
                f"NEMAR mirror {self.nemar_accession} {self.mirror_version or 'unknown'} derives from "
                f"OpenNeuro {self.mirror_source_version or 'UNRESOLVED'}, but R1 pins "
                f"{self.canonical_openneuro_accession} {self.canonical_version}. Mirror use is prohibited "
                "without a dated protocol amendment or a mirror release derived from the exact pinned snapshot."
            )


@dataclass(frozen=True)
class NemarMirrorAcquisition:
    root: Path
    archive: Path
    manifest: DatasetManifest
    relationship: NemarMirrorRelationship


def relationship_from_entry(entry: DatasetSourceEntry) -> NemarMirrorRelationship:
    if entry.provider != "openneuro":
        raise ValueError("NEMAR mirror acquisition is only defined for canonical OpenNeuro sources")
    if not entry.nemar_accession:
        raise ValueError("registry entry has no NEMAR mirror relationship")
    return NemarMirrorRelationship(
        canonical_openneuro_accession=entry.provider_dataset_id,
        nemar_accession=entry.nemar_accession,
        canonical_version=entry.pinned_version,
        mirror_version=entry.nemar_version,
        mirror_source_version=entry.nemar_source_openneuro_version,
        mirror_doi=entry.nemar_doi,
    )


def acquire_nemar_mirror(
    *,
    dataset_key: str,
    entry: DatasetSourceEntry,
    destination: Path,
    importer_schema_version: str,
    license_attested: bool,
    max_bytes: int | None = None,
    cancel=None,
    on_progress=None,
) -> NemarMirrorAcquisition:
    """Acquire an explicitly registered NEMAR mirror while preserving OpenNeuro provenance.

    This is never a silent source substitution. The mirror must declare which canonical OpenNeuro
    snapshot it derives from, and that snapshot must exactly equal the R1 registry pin.
    """
    if not license_attested:
        raise LicenseGateError("explicit dataset license attestation is required before acquisition")
    relationship = relationship_from_entry(entry)
    relationship.require_exact_source_snapshot()
    if not entry.nemar_archive_url:
        raise ValueError("registry entry has no NEMAR archive URL")

    root = Path(destination)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"immutable acquisition destination already contains files: {root}")
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{relationship.nemar_accession}-{relationship.mirror_version or 'mirror'}.zip"
    ResumableDownloader().download(
        entry.nemar_archive_url,
        archive,
        max_bytes=max_bytes,
        cancel=cancel,
        on_progress=on_progress,
    )
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    safe_extract_zip(archive, source)
    manifest = build_manifest(
        source,
        source_identifier=dataset_key,
        source_version=entry.pinned_version,
        importer_schema_version=importer_schema_version,
        source_uri_prefix=entry.nemar_archive_url,
    )
    write_manifest(manifest, root / "manifest.json")
    write_provenance(
        provenance_record(
            dataset_key=dataset_key,
            entry=entry,
            manifest=manifest,
            acquisition_method="nemar-explicit-openneuro-mirror-zip",
            extra={
                "canonical_provider": "OpenNeuro",
                "canonical_openneuro_accession": relationship.canonical_openneuro_accession,
                "canonical_openneuro_version": relationship.canonical_version,
                "canonical_openneuro_doi": entry.doi,
                "mirror_provider": "NEMAR",
                "nemar_accession": relationship.nemar_accession,
                "nemar_version": relationship.mirror_version,
                "nemar_doi": relationship.mirror_doi,
                "nemar_source_openneuro_version": relationship.mirror_source_version,
                "mirror_archive_url": entry.nemar_archive_url,
                "archive_sha256": sha256_path(archive),
                "silent_source_substitution": False,
            },
        ),
        root / "provenance.json",
    )
    (root / "mirror-relationship.json").write_text(
        json.dumps({
            "canonical_openneuro_accession": relationship.canonical_openneuro_accession,
            "canonical_openneuro_version": relationship.canonical_version,
            "canonical_openneuro_doi": entry.doi,
            "nemar_accession": relationship.nemar_accession,
            "nemar_version": relationship.mirror_version,
            "nemar_doi": relationship.mirror_doi,
            "nemar_source_openneuro_version": relationship.mirror_source_version,
            "provenance_preserved": True,
            "assertion": relationship.assertion(),
        }, indent=2, sort_keys=True), encoding="utf-8"
    )
    return NemarMirrorAcquisition(root, archive, manifest, relationship)
