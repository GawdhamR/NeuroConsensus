from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlencode

import httpx

from neuroconsensus.data_sources.base import (
    DatasetIntegrityError,
    LicenseGateError,
    NetworkUnavailable,
    ProviderForbidden,
    RehydrationRequired,
    ResumableDownloader,
    SourceUnavailable,
    sha256_path,
)
from neuroconsensus.data_sources.manifests import DatasetManifest, build_manifest, write_manifest
from neuroconsensus.data_sources.provenance import provenance_record, write_provenance
from neuroconsensus.data_sources.registry import DatasetSourceEntry
from neuroconsensus.io.safe_archive import safe_extract_zip

PENNSIEVE_DISCOVER_API = "https://api.pennsieve.io/discover"
PENNSIEVE_PREVIOUS_VERSION_DOCS = "https://docs.pennsieve.io/docs/accessing-previous-versions-of-public-datasets"
PENNSIEVE_530_VERSIONED_S3 = "https://edots-prod-aod-discover-publish50-use1.s3.amazonaws.com/530/"


def pennsieve_access_plan(dataset_key: str, entry: DatasetSourceEntry) -> dict:
    """Return the no-substitution acquisition decision tree for a pinned release.

    This is deliberately useful offline: it gives operators the exact immutable target and
    all provider URLs before any network transfer begins. Historical-version rehydration is
    a fallback only after the exact versioned ZIP route is unavailable; it is not assumed.
    """
    if entry.provider != "pennsieve":
        raise ValueError("entry is not a Pennsieve source")
    historical = bool(entry.observed_latest_version and entry.observed_latest_version != entry.pinned_version)
    return {
        "dataset_key": dataset_key,
        "provider_dataset_id": entry.provider_dataset_id,
        "pinned_version": entry.pinned_version,
        "pinned_doi": entry.doi,
        "observed_latest_version": entry.observed_latest_version,
        "historical_version": historical,
        "exact_versioned_zip_url": download_url(entry.provider_dataset_id, entry.pinned_version),
        "metadata_url": metadata_url(entry.provider_dataset_id, entry.pinned_version),
        "assets_url": assets_url(entry.provider_dataset_id, entry.pinned_version),
        "previous_version_rehydration_docs": PENNSIEVE_PREVIOUS_VERSION_DOCS if historical else None,
        "decision_order": [
            "ATTEMPT_EXACT_VERSIONED_ZIP",
            "IF_PROVIDER_REQUIRES_HISTORICAL_REHYDRATION_REQUEST_IT_IN_DISCOVER",
            "ACQUIRE_ONLY_FROM_THE_EXPLICIT_REHYDRATED_S3_URI_RETURNED_BY_PENNSIEVE",
        ] if historical else ["ATTEMPT_EXACT_VERSIONED_ZIP"],
        "no_substitution_guarantee": (
            f"Never substitute Pennsieve dataset {entry.provider_dataset_id} version "
            f"{entry.observed_latest_version or 'latest'} for frozen version {entry.pinned_version}."
        ),
    }


def _translate_download_failure(entry: DatasetSourceEntry, exc: SourceUnavailable) -> None:
    """Translate low-level transfer failure into an evidence-grade operator action."""
    cause: BaseException | None = exc.__cause__
    while cause is not None:
        if isinstance(cause, httpx.HTTPStatusError):
            status = cause.response.status_code
            if status == 403:
                historical = bool(
                    entry.observed_latest_version
                    and entry.observed_latest_version != entry.pinned_version
                )
                if historical:
                    raise RehydrationRequired(
                        f"Pennsieve exact versioned ZIP returned HTTP 403 for historical "
                        f"dataset {entry.provider_dataset_id} v{entry.pinned_version}. "
                        "Request rehydration in Pennsieve Discover and retry with the explicit "
                        "requester-pays S3 URI via --s3-uri. No newer-version fallback is permitted."
                    ) from exc
                raise ProviderForbidden(
                    f"Pennsieve denied the exact versioned ZIP for dataset "
                    f"{entry.provider_dataset_id} v{entry.pinned_version} (HTTP 403)."
                ) from exc
            if status == 404:
                raise SourceUnavailable(
                    f"Pennsieve exact version {entry.provider_dataset_id} v{entry.pinned_version} "
                    "was not found (HTTP 404); do not substitute another version."
                ) from exc
            if status == 410:
                raise SourceUnavailable(
                    f"Pennsieve exact version {entry.provider_dataset_id} v{entry.pinned_version} "
                    "is unpublished (HTTP 410); do not substitute another version."
                ) from exc
        if isinstance(cause, (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError)):
            raise NetworkUnavailable(
                f"network access to Pennsieve failed for dataset {entry.provider_dataset_id} "
                f"v{entry.pinned_version}: {cause}"
            ) from exc
        cause = cause.__cause__
    raise exc


@dataclass(frozen=True)
class PennsieveAcquisition:
    root: Path
    archive: Path
    manifest: DatasetManifest
    metadata: dict


def metadata_url(dataset_id: str, version: str) -> str:
    return f"{PENNSIEVE_DISCOVER_API}/datasets/{int(dataset_id)}/versions/{int(version)}/metadata"


def assets_url(dataset_id: str, version: str) -> str:
    return f"{PENNSIEVE_DISCOVER_API}/datasets/{int(dataset_id)}/versions/{int(version)}/assets"


def download_url(dataset_id: str, version: str) -> str:
    return (
        f"{PENNSIEVE_DISCOVER_API}/datasets/{int(dataset_id)}/versions/{int(version)}/download?"
        + urlencode({"downloadOrigin": "Discover"})
    )


def fetch_metadata(entry: DatasetSourceEntry, *, timeout_s: float = 30.0) -> dict:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(metadata_url(entry.provider_dataset_id, entry.pinned_version))
        response.raise_for_status()
        value = response.json()
    return value if isinstance(value, dict) else {"raw": value}



def fetch_release_assets(entry: DatasetSourceEntry, *, timeout_s: float = 30.0) -> object:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(assets_url(entry.provider_dataset_id, entry.pinned_version))
        response.raise_for_status()
        return response.json()


def fetch_public_version_metadata(dataset_id: int | str, version: int | str, *, timeout_s: float = 30.0) -> dict:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(metadata_url(str(dataset_id), str(version)))
        response.raise_for_status()
        value = response.json()
    return value if isinstance(value, dict) else {"raw": value}


def fetch_public_version_assets(dataset_id: int | str, version: int | str, *, timeout_s: float = 30.0) -> object:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(assets_url(str(dataset_id), str(version)))
        response.raise_for_status()
        return response.json()


def _versioned_files(metadata: dict, entry: DatasetSourceEntry) -> tuple[list[dict], str]:
    if str(metadata.get("pennsieveDatasetId")) != entry.provider_dataset_id or str(metadata.get("version")) != entry.pinned_version:
        raise DatasetIntegrityError("Pennsieve metadata identity does not match the frozen dataset/version")
    files = metadata.get("files")
    if not isinstance(files, list) or not files:
        raise DatasetIntegrityError("Pennsieve version metadata has no file inventory")
    seen: set[str] = set()
    planned: list[dict] = []
    for file in files:
        path = file.get("path")
        size = file.get("size")
        version_id = file.get("s3VersionId")
        if not isinstance(path, str) or path.startswith("/") or any(
            component in {"", ".", ".."} for component in path.split("/")
        ) or path in seen:
            raise DatasetIntegrityError(f"unsafe or duplicate Pennsieve path: {path}")
        if not isinstance(size, int) or size < 0:
            raise DatasetIntegrityError(f"unknown size for Pennsieve path: {path}")
        # The provider's manifest.json is unversioned in this API response, and
        # the live S3 key now belongs to v2. Never substitute it into v1.
        if path == "manifest.json" and version_id is None:
            continue
        if not isinstance(version_id, str):
            raise DatasetIntegrityError(f"missing S3 version for Pennsieve path: {path}")
        digest = file.get("sha256")
        if digest is not None:
            try:
                raw = base64.b64decode(digest, validate=True)
            except (ValueError, TypeError) as exc:
                raise DatasetIntegrityError(f"invalid SHA256 for Pennsieve path: {path}") from exc
            if len(raw) != 32:
                raise DatasetIntegrityError(f"invalid SHA256 length for Pennsieve path: {path}")
        seen.add(path)
        planned.append({"path": path, "size": size, "version_id": version_id,
                        "sha256": raw.hex() if digest is not None else None})
    planned.sort(key=lambda x: x["path"])
    plan_digest = hashlib.sha256(json.dumps(planned, sort_keys=True).encode()).hexdigest()
    return planned, plan_digest


@contextmanager
def _versioned_acquisition_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".versioned-objects.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DatasetIntegrityError(f"another versioned acquisition is running in {root}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _download_versioned_object(item: dict, source: Path, cancel) -> None:
    path = item["path"]
    version_id = item["version_id"]
    url = PENNSIEVE_530_VERSIONED_S3 + quote(path, safe="/") + "?" + urlencode({"versionId": version_id})
    # A separate downloader/client per worker avoids sharing mutable HTTP state.
    ResumableDownloader().download(
        url, source / path, expected_size=item["size"],
        expected_sha256=item["sha256"],
        expected_response_header=("x-amz-version-id", version_id),
        max_bytes=item["size"], cancel=cancel,
    )


def _acquire_pennsieve_versioned_objects_unlocked(
    *, dataset_key: str, entry: DatasetSourceEntry, destination: Path,
    importer_schema_version: str, license_attested: bool,
    max_bytes: int | None = None, cancel=None, on_progress=None,
    workers: int = 6,
) -> PennsieveAcquisition:
    """Resume immutable historical S3 objects using the v1 inventory and version IDs.

    A source manifest is published only after every object matches its recorded size,
    digest (when present), and S3 version. A state file prevents a partial directory
    from being resumed against a different provider inventory.
    """
    if entry.provider != "pennsieve" or dataset_key != "pennsieve-530" or entry.pinned_version != "1":
        raise ValueError("versioned-object route is frozen to Pennsieve 530 version 1")
    if not license_attested:
        raise LicenseGateError("explicit dataset license attestation is required before acquisition")
    metadata = fetch_metadata(entry)
    planned, digest = _versioned_files(metadata, entry)
    expected_total = sum(x["size"] for x in planned)
    if max_bytes is not None and expected_total > max_bytes:
        raise DatasetIntegrityError(f"inventory exceeds configured maximum of {max_bytes} bytes")
    root = Path(destination)
    state_path = root / ".versioned-objects-state.json"
    state = {"dataset_key": dataset_key, "version": "1", "inventory_sha256": digest,
             "s3_base": PENNSIEVE_530_VERSIONED_S3}
    if root.exists() and any(p.name != ".versioned-objects.lock" for p in root.iterdir()):
        if not state_path.is_file() or json.loads(state_path.read_text(encoding="utf-8")) != state:
            raise FileExistsError(f"nonmatching partial acquisition directory: {root}")
        if (root / "manifest.json").exists():
            raise FileExistsError(f"completed acquisition already has a manifest: {root}")
    else:
        root.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    source = root / "source"
    source.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_versioned_object, item, source, cancel) for item in planned]
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
            if on_progress:
                on_progress(completed, len(planned))
    # Ensure no incomplete or unexpected objects enter the immutable source manifest.
    expected_paths = {x["path"] for x in planned}
    observed_paths = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    # Earlier interrupted transfers can leave resumable sidecars after the final
    # versioned object has been verified. Remove only a sidecar whose exact target
    # is already in the pinned inventory and present on disk.
    for extra in observed_paths - expected_paths:
        path = source / extra
        if extra.endswith(".part"):
            target = extra.removesuffix(".part")
        elif path.name.startswith(".") and ".edf." in path.name:
            target = (path.parent / path.name[1:].split(".edf.")[0]).relative_to(source).as_posix() + ".edf"
        else:
            continue
        if target in expected_paths and (source / target).is_file():
            path.unlink()
    observed_paths = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if observed_paths != expected_paths:
        raise DatasetIntegrityError("versioned source inventory does not match downloaded files")
    manifest = build_manifest(
        source, source_identifier=dataset_key, source_version="1",
        importer_schema_version=importer_schema_version,
        source_uri_prefix=PENNSIEVE_530_VERSIONED_S3.rstrip("/"),
        exclude_runtime_artifacts=False,
    )
    if len(manifest.files) != len(planned) or sum(x.bytes for x in manifest.files) != expected_total:
        raise DatasetIntegrityError("downloaded source manifest does not match frozen inventory")
    write_provenance(
        provenance_record(
            dataset_key=dataset_key, entry=entry, manifest=manifest,
            acquisition_method="pennsieve-v1-version-pinned-s3-objects",
            extra={"inventory_sha256": digest, "file_count": len(planned),
                   "expected_bytes": expected_total, "s3_base": PENNSIEVE_530_VERSIONED_S3},
        ), root / "provenance.json",
    )
    write_manifest(manifest, root / "manifest.json")
    return PennsieveAcquisition(root, root / "manifest.json", manifest, metadata)


def acquire_pennsieve_versioned_objects(
    *, dataset_key: str, entry: DatasetSourceEntry, destination: Path,
    importer_schema_version: str, license_attested: bool,
    max_bytes: int | None = None, cancel=None, on_progress=None,
    workers: int = 6,
) -> PennsieveAcquisition:
    """Download pinned files in parallel while locking a single resumable directory."""
    if workers < 1 or workers > 8:
        raise ValueError("versioned-object workers must be between 1 and 8")
    with _versioned_acquisition_lock(Path(destination)):
        return _acquire_pennsieve_versioned_objects_unlocked(
            dataset_key=dataset_key, entry=entry, destination=destination,
            importer_schema_version=importer_schema_version,
            license_attested=license_attested, max_bytes=max_bytes,
            cancel=cancel, on_progress=on_progress, workers=workers,
        )



def acquire_pennsieve_rehydrated_s3(
    *,
    dataset_key: str,
    entry: DatasetSourceEntry,
    destination: Path,
    importer_schema_version: str,
    license_attested: bool,
    s3_uri: str,
) -> PennsieveAcquisition:
    """Acquire an explicitly rehydrated/version-pinned Pennsieve release from S3.

    Previous Pennsieve versions may require Discover rehydration. The resulting S3 URI
    is an explicit external input and is never guessed. Requester-pays transfer keeps the
    version identity controlled by the operator-provided Pennsieve rehydration result.
    """
    if entry.provider != "pennsieve":
        raise ValueError("entry is not a Pennsieve source")
    if not license_attested:
        raise LicenseGateError("explicit dataset license attestation is required before acquisition")
    version = entry.assert_version(entry.pinned_version)
    if not s3_uri.startswith("s3://"):
        raise ValueError("s3_uri must be the explicit s3:// URI returned by Pennsieve Discover rehydration")
    aws = shutil.which("aws")
    if not aws:
        raise RuntimeError("AWS CLI is required for Pennsieve requester-pays S3 acquisition")
    root = Path(destination)
    source = root / "source"
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"immutable acquisition destination already contains files: {root}")
    source.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [aws, "s3", "sync", s3_uri, str(source), "--request-payer", "requester", "--no-progress"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Pennsieve rehydrated S3 transfer failed ({proc.returncode}): {proc.stderr[-2000:]}")
    manifest = build_manifest(
        source,
        source_identifier=dataset_key,
        source_version=version,
        importer_schema_version=importer_schema_version,
        source_uri_prefix=s3_uri,
    )
    write_manifest(manifest, root / "manifest.json")
    try:
        metadata = fetch_metadata(entry)
    except Exception as exc:
        metadata = {"metadata_fetch_error": exc.__class__.__name__}
    write_provenance(
        provenance_record(
            dataset_key=dataset_key,
            entry=entry,
            manifest=manifest,
            acquisition_method="pennsieve-discover-rehydrated-requester-pays-s3",
            extra={"rehydrated_s3_uri": s3_uri, "aws_sync_stdout_tail": proc.stdout[-1000:]},
        ),
        root / "provenance.json",
    )
    return PennsieveAcquisition(root, root / "manifest.json", manifest, metadata)

def acquire_pennsieve(
    *,
    dataset_key: str,
    entry: DatasetSourceEntry,
    destination: Path,
    importer_schema_version: str,
    license_attested: bool,
    max_bytes: int | None = None,
    cancel=None,
    on_progress=None,
) -> PennsieveAcquisition:
    if entry.provider != "pennsieve":
        raise ValueError("entry is not a Pennsieve source")
    if not license_attested:
        raise LicenseGateError("explicit dataset license attestation is required before acquisition")
    version = entry.assert_version(entry.pinned_version)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{dataset_key}-v{version}.zip"
    downloader = ResumableDownloader()
    try:
        downloader.download(
            download_url(entry.provider_dataset_id, version),
            archive,
            max_bytes=max_bytes,
            cancel=cancel,
            on_progress=on_progress,
        )
    except SourceUnavailable as exc:
        _translate_download_failure(entry, exc)
    extracted = root / "source"
    if extracted.exists() and any(extracted.iterdir()):
        raise FileExistsError(f"immutable raw extraction already exists: {extracted}")
    extracted.mkdir(parents=True, exist_ok=True)
    safe_extract_zip(archive, extracted)
    # Metadata failures after signal acquisition are recorded but do not justify substituting metadata.
    try:
        metadata = fetch_metadata(entry)
    except Exception as exc:  # network/provider metadata can fail independently
        metadata = {"metadata_fetch_error": exc.__class__.__name__}
    manifest = build_manifest(
        extracted,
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
            acquisition_method="pennsieve-discover-versioned-zip",
            extra={"archive_sha256": sha256_path(archive)},
        ),
        root / "provenance.json",
    )
    return PennsieveAcquisition(root, archive, manifest, metadata)
