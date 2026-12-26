from __future__ import annotations

import json
import os
import shutil
import subprocess

import httpx
from dataclasses import dataclass
from pathlib import Path

from neuroconsensus.data_sources.base import (
    CredentialRequired,
    ExternalToolUnavailable,
    LicenseGateError,
    NetworkUnavailable,
    SourceUnavailable,
    VersionMismatch,
)
from neuroconsensus.data_sources.manifests import DatasetManifest, build_manifest, write_manifest
from neuroconsensus.data_sources.provenance import provenance_record, write_provenance
from neuroconsensus.data_sources.registry import DatasetSourceEntry


@dataclass(frozen=True)
class OpenNeuroAcquisition:
    root: Path
    source_root: Path
    manifest: DatasetManifest
    git_commit: str


OPENNEURO_GRAPHQL = "https://openneuro.org/crn/graphql"


def fetch_snapshot_audit(
    entry: DatasetSourceEntry,
    *,
    timeout_s: float = 60.0,
    client_factory=None,
) -> dict:
    """Query exact OpenNeuro snapshot metadata/file tree without annexed payloads."""
    if entry.provider != "openneuro":
        raise ValueError("entry is not an OpenNeuro source")
    dataset = entry.provider_dataset_id.replace('"', '')
    tag = entry.pinned_version.replace('"', '')
    query = (
        'query SnapshotAudit { snapshot(datasetId: "' + dataset + '", tag: "' + tag + '") {'
        ' id tag description { Name DatasetDOI }'
        ' files(recursive: true) { id filename size directory annexed }'
        ' } }'
    )
    factory = client_factory or (lambda: httpx.Client(timeout=timeout_s, follow_redirects=True))
    try:
        with factory() as client:
            response = client.post(OPENNEURO_GRAPHQL, json={"query": query})
            response.raise_for_status()
            payload = response.json()
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError) as exc:
        raise NetworkUnavailable(
            f"network access to OpenNeuro GraphQL failed for {dataset} {tag}: {exc}"
        ) from exc
    except httpx.HTTPError as exc:
        raise SourceUnavailable(
            f"OpenNeuro GraphQL request failed for {dataset} {tag}: {exc}"
        ) from exc
    errors = payload.get("errors") if isinstance(payload, dict) else None
    if errors:
        raise SourceUnavailable(f"OpenNeuro GraphQL returned errors for {dataset} {tag}: {errors}")
    snapshot = ((payload.get("data") or {}).get("snapshot")) if isinstance(payload, dict) else None
    if not snapshot:
        raise VersionMismatch(f"OpenNeuro snapshot {dataset} {tag} is not available")
    if str(snapshot.get("tag")) != tag:
        raise VersionMismatch(
            f"OpenNeuro returned tag {snapshot.get('tag')!r}; R1 requires exact tag {tag!r}"
        )
    description = snapshot.get("description") or {}
    observed_doi = str(description.get("DatasetDOI") or "").removeprefix("doi:")
    expected_doi = str(entry.doi or "").removeprefix("https://doi.org/")
    doi_match = not expected_doi or observed_doi.lower() == expected_doi.lower()
    if expected_doi and observed_doi and not doi_match:
        raise VersionMismatch(
            f"OpenNeuro snapshot DOI mismatch for {dataset} {tag}: expected {expected_doi}, observed {observed_doi}"
        )
    files = [row for row in (snapshot.get("files") or []) if isinstance(row, dict)]
    regular = [row for row in files if not row.get("directory")]
    subjects = sorted({
        str(row.get("filename", "")).split("/")[0]
        for row in regular
        if str(row.get("filename", "")).startswith("sub-")
    })
    return {
        "provider": "OpenNeuro",
        "dataset_id": dataset,
        "pinned_version": tag,
        "snapshot_id": snapshot.get("id"),
        "snapshot_tag": snapshot.get("tag"),
        "name": description.get("Name"),
        "dataset_doi": observed_doi or None,
        "registry_doi": expected_doi or None,
        "doi_match": doi_match,
        "file_entries": len(regular),
        "directory_entries": len(files) - len(regular),
        "annexed_files": sum(bool(row.get("annexed")) for row in regular),
        "declared_bytes": sum(int(row.get("size") or 0) for row in regular),
        "subject_directories": subjects,
        "subject_count_from_paths": len(subjects),
        "raw_data_acquired": False,
        "status": "EXACT_SNAPSHOT_METADATA_AUDITED",
        "warning": "Metadata/file-tree audit is not raw-data acquisition or real-data validation.",
        "graphql_endpoint": OPENNEURO_GRAPHQL,
    }


def _require_executable(name: str) -> str:
    value = shutil.which(name)
    if not value:
        raise ExternalToolUnavailable(
            f"{name} is required for exact OpenNeuro snapshot acquisition. "
            "NeuroConsensus will not silently fall back to the unversioned S3 latest snapshot."
        )
    return value


def _run(argv: list[str], *, cwd: Path | None = None) -> str:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(argv)}\n{proc.stderr[-2000:]}"
        )
    return proc.stdout.strip()


def acquire_openneuro(
    *,
    dataset_key: str,
    entry: DatasetSourceEntry,
    destination: Path,
    importer_schema_version: str,
    license_attested: bool,
) -> OpenNeuroAcquisition:
    """Acquire an exact OpenNeuro snapshot without using an unversioned S3 substitution.

    OpenNeuro represents snapshots as Git tags. The official CLI establishes the dataset Git/
    git-annex relationship; the implementation then checks out the frozen tag and retrieves annexed
    content using DataLad or git-annex. This is intentionally strict: if exact snapshot tooling is not
    present, acquisition is BLOCKED rather than silently pulling the latest S3 state.
    """
    if entry.provider != "openneuro":
        raise ValueError("entry is not an OpenNeuro source")
    if not license_attested:
        raise LicenseGateError("explicit dataset license attestation is required before acquisition")
    version = entry.assert_version(entry.pinned_version)
    openneuro = _require_executable("openneuro")
    api_key = os.environ.get("OPENNEURO_API_KEY", "").strip()
    if not api_key:
        raise CredentialRequired(
            "OPENNEURO_API_KEY is required for the reproducible OpenNeuro CLI workflow. "
            "Public datasets remain browser-downloadable without an account, but current OpenNeuro CLI/git "
            "documentation requires authenticated setup. Inject the key via environment/secret manager; "
            "never commit it to the repository."
        )
    # Current OpenNeuro CLI documentation requires a login/setup step for downloads.  Supplying the
    # API key through the environment keeps credentials out of command arguments, logs, and source.
    _run([openneuro, "login", "--error-reporting", "true"])
    git = _require_executable("git")
    datalad = shutil.which("datalad")
    git_annex = shutil.which("git-annex")
    if not datalad and not git_annex:
        raise ExternalToolUnavailable("datalad or git-annex is required to retrieve OpenNeuro annexed objects")

    root = Path(destination)
    source_root = root / "source"
    if source_root.exists() and any(source_root.iterdir()):
        raise FileExistsError(f"immutable raw snapshot already exists: {source_root}")
    root.mkdir(parents=True, exist_ok=True)
    _run([openneuro, "download", entry.provider_dataset_id, str(source_root)])
    tags = set(_run([git, "tag", "--list"], cwd=source_root).splitlines())
    if version not in tags:
        raise VersionMismatch(
            f"OpenNeuro snapshot tag {version!r} is unavailable locally; tags include {sorted(tags)[-10:]}"
        )
    _run([git, "checkout", "--detach", version], cwd=source_root)
    if datalad:
        _run([datalad, "get", "-r", "."], cwd=source_root)
    else:
        _run([git_annex, "get", "."], cwd=source_root)
    commit = _run([git, "rev-parse", "HEAD"], cwd=source_root)
    manifest = build_manifest(
        source_root,
        source_identifier=dataset_key,
        source_version=version,
        importer_schema_version=importer_schema_version,
        source_uri_prefix=str(entry.canonical_url),
    )
    write_manifest(manifest, root / "manifest.json")
    write_provenance(
        provenance_record(
            dataset_key=dataset_key,
            entry=entry,
            manifest=manifest,
            acquisition_method="openneuro-cli-git-tag-annex",
            extra={"git_commit": commit},
        ),
        root / "provenance.json",
    )
    return OpenNeuroAcquisition(root, source_root, manifest, commit)
