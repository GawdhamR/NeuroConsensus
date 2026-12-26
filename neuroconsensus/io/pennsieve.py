from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

import httpx


PENNSIEVE_DISCOVER_API = "https://api.pennsieve.io/discover"


@dataclass(frozen=True)
class PennsieveDiscoverSource:
    dataset_id: int
    version_id: int
    download_origin: str = "Discover"

    def __post_init__(self) -> None:
        if self.dataset_id <= 0 or self.version_id <= 0:
            raise ValueError("Pennsieve dataset/version IDs must be positive integers")
        if self.download_origin not in {"Discover", "SPARC"}:
            raise ValueError("unsupported Pennsieve download origin")

    @property
    def download_url(self) -> str:
        query = urlencode({"downloadOrigin": self.download_origin})
        return f"{PENNSIEVE_DISCOVER_API}/datasets/{self.dataset_id}/versions/{self.version_id}/download?{query}"

    @property
    def metadata_url(self) -> str:
        return f"{PENNSIEVE_DISCOVER_API}/datasets/{self.dataset_id}/versions/{self.version_id}/metadata"


def stream_public_dataset_zip(
    source: PennsieveDiscoverSource,
    destination: Path,
    *,
    max_bytes: int,
    timeout_s: float = 120.0,
) -> tuple[str, int]:
    """Stream an authorized public Discover ZIP without buffering it in application memory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    size = 0
    try:
        with httpx.stream("GET", source.download_url, timeout=httpx.Timeout(timeout_s, read=None), follow_redirects=True) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if "zip" not in content_type and "octet-stream" not in content_type:
                raise ValueError(f"unexpected Pennsieve content type: {content_type or 'missing'}")
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError("Pennsieve dataset exceeds configured import limit")
                    sha.update(chunk)
                    handle.write(chunk)
        with destination.open("rb") as handle:
            magic = handle.read(2)
        if size < 4 or magic != b"PK":
            raise ValueError("Pennsieve download is not a ZIP archive")
        return sha.hexdigest(), size
    except Exception:
        destination.unlink(missing_ok=True)
        raise
