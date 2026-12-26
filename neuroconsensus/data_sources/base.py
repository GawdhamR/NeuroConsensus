from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import httpx


class CompletionStatus(StrEnum):
    NOT_STARTED = "NOT_STARTED"
    BLOCKED = "BLOCKED"
    SCAFFOLDED = "SCAFFOLDED"
    IMPLEMENTED_UNTESTED = "IMPLEMENTED_UNTESTED"
    TESTED_LOCALLY = "TESTED_LOCALLY"
    INTEGRATED_END_TO_END = "INTEGRATED_END_TO_END"
    DEPLOYED = "DEPLOYED"
    VALIDATED_ON_REAL_DATA = "VALIDATED_ON_REAL_DATA"
    EXTERNALLY_VALIDATED = "EXTERNALLY_VALIDATED"


class DataSourceError(RuntimeError):
    code = "DATA_SOURCE_ERROR"


class SourceUnavailable(DataSourceError):
    code = "SOURCE_UNAVAILABLE"


class NetworkUnavailable(SourceUnavailable):
    code = "NETWORK_UNAVAILABLE"


class RehydrationRequired(DataSourceError):
    code = "REHYDRATION_REQUIRED"


class ProviderForbidden(DataSourceError):
    code = "PROVIDER_FORBIDDEN"


class VersionMismatch(DataSourceError):
    code = "VERSION_MISMATCH"


class ChecksumMismatch(DataSourceError):
    code = "CHECKSUM_MISMATCH"


class AcquisitionCancelled(DataSourceError):
    code = "ACQUISITION_CANCELLED"


class ExternalToolUnavailable(DataSourceError):
    code = "EXTERNAL_TOOL_UNAVAILABLE"


class LicenseGateError(DataSourceError):
    code = "LICENSE_GATE_BLOCKED"


class CredentialRequired(DataSourceError):
    code = "CREDENTIAL_REQUIRED"


class DatasetIntegrityError(DataSourceError):
    code = "DATASET_INTEGRITY_FAILURE"


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    sha256: str
    size_bytes: int
    source_uri: str
    etag: str | None
    resumed_from_bytes: int
    attempts: int


def sha256_path(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ResumableDownloader:
    """Bounded-memory HTTP downloader with safe resume, retry and atomic finalization.

    The final path is never exposed until the complete payload has been hashed and, when
    supplied, matched against the expected checksum. A partial transfer is stored as
    ``<name>.part`` and can be resumed when the origin honors Range requests.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 120.0,
        retries: int = 4,
        backoff_s: float = 0.75,
        chunk_size: int = 1024 * 1024,
        rate_limit_bytes_per_s: int | None = None,
        client_factory: Callable[[], httpx.Client] | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.retries = max(1, retries)
        self.backoff_s = max(0.0, backoff_s)
        self.chunk_size = max(64 * 1024, chunk_size)
        self.rate_limit_bytes_per_s = rate_limit_bytes_per_s
        self.client_factory = client_factory or (
            lambda: httpx.Client(timeout=httpx.Timeout(self.timeout_s, read=None), follow_redirects=True)
        )

    def download(
        self,
        url: str,
        destination: Path,
        *,
        expected_sha256: str | None = None,
        expected_size: int | None = None,
        expected_response_header: tuple[str, str] | None = None,
        max_bytes: int | None = None,
        headers: Mapping[str, str] | None = None,
        cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> DownloadResult:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        if destination.exists():
            if expected_size is not None and destination.stat().st_size != expected_size:
                raise ChecksumMismatch(f"existing destination size mismatch: {destination}")
            existing_sha = sha256_path(destination)
            if expected_sha256 and existing_sha.lower() != expected_sha256.lower():
                raise ChecksumMismatch(f"existing destination checksum mismatch: {destination}")
            return DownloadResult(
                destination,
                existing_sha,
                destination.stat().st_size,
                url,
                None,
                destination.stat().st_size,
                0,
            )

        original_partial_size = partial.stat().st_size if partial.exists() else 0
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            if cancel and cancel():
                raise AcquisitionCancelled("download cancelled before request")
            resume_from = partial.stat().st_size if partial.exists() else 0
            req_headers = dict(headers or {})
            if resume_from:
                req_headers["Range"] = f"bytes={resume_from}-"
            try:
                with self.client_factory() as client:  # noqa: SIM117 - stream requires the opened client
                    with client.stream("GET", url, headers=req_headers) as response:
                        if response.status_code == 416 and resume_from:
                            # The partial may already be complete. Verify below.
                            response.close()
                        else:
                            response.raise_for_status()
                            if expected_response_header:
                                name, value = expected_response_header
                                if response.headers.get(name) != value:
                                    raise DatasetIntegrityError(
                                        f"unexpected {name} for {url}: expected {value}, "
                                        f"observed {response.headers.get(name)}"
                                    )
                            append = resume_from > 0 and response.status_code == 206
                            if append and (expected_size is not None or expected_response_header is not None):
                                content_range = response.headers.get("content-range", "")
                                if not content_range.startswith(f"bytes {resume_from}-"):
                                    raise DatasetIntegrityError(
                                        f"invalid resume offset for {url}: {content_range}"
                                    )
                            if resume_from and response.status_code == 200:
                                # Origin ignored Range; restart rather than concatenate duplicate data.
                                partial.unlink(missing_ok=True)
                                resume_from = 0
                                append = False
                            total_header = response.headers.get("content-length")
                            remaining = int(total_header) if total_header and total_header.isdigit() else None
                            total = (resume_from + remaining) if remaining is not None else None
                            mode = "ab" if append else "wb"
                            transferred = resume_from
                            started = time.monotonic()
                            with partial.open(mode) as handle:
                                for chunk in response.iter_bytes(chunk_size=self.chunk_size):
                                    if cancel and cancel():
                                        raise AcquisitionCancelled("download cancellation requested")
                                    transferred += len(chunk)
                                    if max_bytes is not None and transferred > max_bytes:
                                        raise DatasetIntegrityError(
                                            f"download exceeds configured maximum of {max_bytes} bytes"
                                        )
                                    handle.write(chunk)
                                    if on_progress:
                                        on_progress(transferred, total)
                                    if self.rate_limit_bytes_per_s:
                                        elapsed = max(time.monotonic() - started, 1e-6)
                                        expected_elapsed = (transferred - resume_from) / self.rate_limit_bytes_per_s
                                        if expected_elapsed > elapsed:
                                            time.sleep(expected_elapsed - elapsed)
                            etag = response.headers.get("etag")

                if not partial.exists():
                    raise SourceUnavailable("source returned no local payload")
                size = partial.stat().st_size
                if expected_size is not None and size != expected_size:
                    raise SourceUnavailable(
                        f"incomplete source object {url}: expected {expected_size} bytes, got {size}"
                    )
                if max_bytes is not None and size > max_bytes:
                    raise DatasetIntegrityError("completed download exceeds configured maximum")
                sha = sha256_path(partial)
                if expected_sha256 and sha.lower() != expected_sha256.lower():
                    raise ChecksumMismatch(
                        f"checksum mismatch for {url}: expected {expected_sha256}, observed {sha}"
                    )
                os.replace(partial, destination)
                return DownloadResult(
                    destination,
                    sha,
                    size,
                    url,
                    etag if "etag" in locals() else None,
                    original_partial_size,
                    attempt,
                )
            except AcquisitionCancelled:
                raise
            except ChecksumMismatch:
                # Corrupt data must not be retried by appending to the same partial.
                partial.unlink(missing_ok=True)
                raise
            except (httpx.HTTPError, OSError, DatasetIntegrityError) as exc:
                last_error = exc
                if isinstance(exc, DatasetIntegrityError):
                    raise
                if attempt < self.retries:
                    time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        raise SourceUnavailable(f"download failed after {self.retries} attempts: {last_error}") from last_error
