from __future__ import annotations

import shlex
import subprocess
import tempfile
from pathlib import Path

from backend.app.settings import Settings


ZIP_MIME_TYPES = {"application/zip", "application/x-zip-compressed", "application/octet-stream"}


def validate_upload_declaration(filename: str, content_type: str) -> str:
    normalized = Path(filename).name.strip()
    if not normalized or normalized != filename.replace("\\", "/").split("/")[-1]:
        raise ValueError("unsafe filename")
    if any(ord(c) < 32 for c in normalized):
        raise ValueError("filename contains control characters")
    if Path(normalized).suffix.lower() != ".zip":
        raise ValueError("BIDS uploads must be ZIP archives; recording formats are supported inside BIDS")
    if content_type.lower().split(";", 1)[0].strip() not in ZIP_MIME_TYPES:
        raise ValueError("declared MIME type is not an accepted ZIP type")
    return normalized


def scan_upload_file(path: Path, settings: Settings) -> str:
    """Optional local malware-scanner integration point using a file path, not RAM bytes."""
    if not settings.malware_scan_command:
        if settings.malware_scan_required:
            raise RuntimeError("malware scanner is required but not configured")
        return "not_configured"
    command = [*shlex.split(settings.malware_scan_command), str(Path(path))]
    result = subprocess.run(command, capture_output=True, timeout=120, check=False)
    if result.returncode != 0:
        raise ValueError("malware scanner rejected the upload")
    return "passed"


def scan_upload_bytes(data: bytes, settings: Settings) -> str:
    """Compatibility wrapper for small test payloads."""
    with tempfile.NamedTemporaryFile(prefix="nc-upload-scan-", suffix=".zip") as tf:
        tf.write(data); tf.flush()
        return scan_upload_file(Path(tf.name), settings)
