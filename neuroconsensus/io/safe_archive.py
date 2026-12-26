from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ArchiveLimits:
    max_compressed_bytes: int = 15 * 1024**3
    max_decompressed_bytes: int = 60 * 1024**3
    max_files: int = 20_000
    max_ratio: float = 100.0
    allowed_suffixes: tuple[str, ...] = (
        ".json", ".tsv", ".csv", ".txt", ".md", ".edf", ".bdf", ".vhdr", ".vmrk",
        ".eeg", ".set", ".fdt", ".mat", ".nii", ".gz", ".xml", ".jsonld",
    )


class UnsafeArchiveError(ValueError):
    """Raised when an uploaded archive violates extraction safety constraints."""


def inspect_zip(path: str | Path, limits: ArchiveLimits = ArchiveLimits()) -> list[zipfile.ZipInfo]:
    archive = Path(path)
    if archive.stat().st_size > limits.max_compressed_bytes:
        raise UnsafeArchiveError("archive exceeds compressed-size limit")
    if not zipfile.is_zipfile(archive):
        raise UnsafeArchiveError("file is not a valid ZIP archive")
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > limits.max_files:
            raise UnsafeArchiveError("archive file-count limit exceeded")
        total = 0
        for info in infos:
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts or "\x00" in info.filename:
                raise UnsafeArchiveError(f"unsafe archive path: {info.filename}")
            if any(len(part) > 255 for part in p.parts):
                raise UnsafeArchiveError(f"archive path component too long: {info.filename}")
            if not info.is_dir():
                suffix = Path(p.name).suffix.lower()
                extensionless_ok = p.name.upper() in {"README", "CHANGES", "LICENSE", "COPYING"}
                if suffix not in limits.allowed_suffixes and not extensionless_ok:
                    raise UnsafeArchiveError(f"file extension is not allowed in BIDS archive: {info.filename}")
            mode = info.external_attr >> 16
            if mode and (mode & 0o170000) == 0o120000:
                raise UnsafeArchiveError(f"symlink rejected: {info.filename}")
            total += info.file_size
            ratio = info.file_size / max(1, info.compress_size)
            if ratio > limits.max_ratio:
                raise UnsafeArchiveError(f"compression ratio too high: {info.filename}")
        if total > limits.max_decompressed_bytes:
            raise UnsafeArchiveError("archive exceeds decompressed-size limit")
        return infos


def safe_extract_zip(path: str | Path, destination: str | Path, limits: ArchiveLimits = ArchiveLimits()) -> None:
    infos = inspect_zip(path, limits)
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        for info in infos:
            target = (dest / info.filename).resolve()
            if os.path.commonpath([str(dest), str(target)]) != str(dest):
                raise UnsafeArchiveError(f"zip-slip attempt: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
