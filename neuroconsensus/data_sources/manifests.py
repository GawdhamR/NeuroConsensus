from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from neuroconsensus.data_sources.base import ChecksumMismatch, sha256_path


@dataclass(frozen=True)
class ManifestEntry:
    relative_path: str
    bytes: int
    sha256: str
    retrieval_timestamp: str | None
    source_uri: str | None
    etag: str | None
    source_version: str
    local_object_key: str


@dataclass(frozen=True)
class DatasetManifest:
    manifest_version: int
    source_identifier: str
    source_version: str
    importer_schema_version: str
    generated_at: str
    files: tuple[ManifestEntry, ...]

    def to_dict(self) -> dict:
        return {
            "manifest_version": self.manifest_version,
            "source_identifier": self.source_identifier,
            "source_version": self.source_version,
            "importer_schema_version": self.importer_schema_version,
            "generated_at": self.generated_at,
            "files": [asdict(x) for x in self.files],
            "dataset_fingerprint": self.fingerprint(),
        }

    def fingerprint(self) -> str:
        payload = {
            "source_identifier": self.source_identifier,
            "source_version": self.source_version,
            "importer_schema_version": self.importer_schema_version,
            "files": [
                {"relative_path": f.relative_path, "bytes": f.bytes, "sha256": f.sha256}
                for f in sorted(self.files, key=lambda x: x.relative_path)
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def build_manifest(
    root: Path,
    *,
    source_identifier: str,
    source_version: str,
    importer_schema_version: str,
    source_uri_prefix: str | None = None,
    exclude_runtime_artifacts: bool = True,
) -> DatasetManifest:
    root = Path(root).resolve()
    entries: list[ManifestEntry] = []
    now = datetime.now(UTC).isoformat()
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.as_posix()):
        rel = path.relative_to(root).as_posix()
        # Runtime/manifest artifacts are outputs, not source inputs.
        if exclude_runtime_artifacts and (rel in {"manifest.json", "provenance.json"} or rel.startswith(".git/")):
            continue
        entries.append(
            ManifestEntry(
                relative_path=rel,
                bytes=path.stat().st_size,
                sha256=sha256_path(path),
                retrieval_timestamp=now,
                source_uri=(source_uri_prefix.rstrip("/") + "/" + rel) if source_uri_prefix else None,
                etag=None,
                source_version=source_version,
                local_object_key=rel,
            )
        )
    return DatasetManifest(1, source_identifier, source_version, importer_schema_version, now, tuple(entries))


def write_manifest(manifest: DatasetManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def read_manifest(path: Path) -> DatasetManifest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = tuple(ManifestEntry(**x) for x in raw["files"])
    return DatasetManifest(
        manifest_version=int(raw["manifest_version"]),
        source_identifier=str(raw["source_identifier"]),
        source_version=str(raw["source_version"]),
        importer_schema_version=str(raw["importer_schema_version"]),
        generated_at=str(raw["generated_at"]),
        files=files,
    )


def verify_manifest(root: Path, manifest: DatasetManifest) -> dict:
    root = Path(root)
    missing: list[str] = []
    mismatches: list[dict] = []
    for entry in manifest.files:
        path = root / entry.relative_path
        if not path.is_file():
            missing.append(entry.relative_path)
            continue
        observed_size = path.stat().st_size
        if observed_size != entry.bytes:
            mismatches.append(
                {"path": entry.relative_path, "field": "bytes", "expected": entry.bytes, "observed": observed_size}
            )
            continue
        observed_sha = sha256_path(path)
        if observed_sha != entry.sha256:
            mismatches.append(
                {"path": entry.relative_path, "field": "sha256", "expected": entry.sha256, "observed": observed_sha}
            )
    passed = not missing and not mismatches
    return {
        "passed": passed,
        "source_identifier": manifest.source_identifier,
        "source_version": manifest.source_version,
        "dataset_fingerprint": manifest.fingerprint(),
        "files_expected": len(manifest.files),
        "missing": missing,
        "mismatches": mismatches,
    }


def require_verified_manifest(root: Path, manifest: DatasetManifest) -> dict:
    result = verify_manifest(root, manifest)
    if not result["passed"]:
        raise ChecksumMismatch(json.dumps(result, sort_keys=True))
    return result
