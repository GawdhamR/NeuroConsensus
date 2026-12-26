from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from typing import Protocol

import boto3

from backend.app.settings import Settings


class Storage(Protocol):
    def put_bytes(self, key: str, data: bytes) -> tuple[str, int]: ...
    def put_file(self, key: str, path: Path) -> tuple[str, int]: ...
    def get_bytes(self, key: str) -> bytes: ...
    def get_file(self, key: str, destination: Path) -> Path: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...

class StorageError(RuntimeError):
    """Raised when managed object storage cannot safely complete an operation."""


@dataclass
class LocalStorage:
    root: Path
    signing_secret: str

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise StorageError("unsafe storage key")
        return p

    def put_bytes(self, key: str, data: bytes) -> tuple[str, int]:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest(), len(data)

    def put_file(self, key: str, path: Path) -> tuple[str, int]:
        source = Path(path)
        sha = hashlib.sha256()
        size = 0
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("wb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                sha.update(chunk); size += len(chunk); dst.write(chunk)
        return sha.hexdigest(), size

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def get_file(self, key: str, destination: Path) -> Path:
        source = self._path(key)
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, destination.open("wb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
        return destination

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def signed_token(self, artifact_id: str, expires_in: int = 300) -> str:
        exp = int(time.time()) + expires_in
        payload = f"{artifact_id}:{exp}".encode()
        sig = hmac.new(self.signing_secret.encode(), payload, hashlib.sha256).hexdigest()
        return urlencode({"exp": exp, "sig": sig})

    def verify_token(self, artifact_id: str, exp: int, sig: str) -> bool:
        if exp < int(time.time()):
            return False
        payload = f"{artifact_id}:{exp}".encode()
        expected = hmac.new(self.signing_secret.encode(), payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)


class S3Storage:
    def __init__(self, settings: Settings) -> None:
        if not settings.s3_bucket:
            raise StorageError("S3 bucket is not configured")
        self.bucket = settings.s3_bucket
        self.client = boto3.client("s3", endpoint_url=settings.s3_endpoint_url, region_name=settings.aws_region)

    def put_bytes(self, key: str, data: bytes) -> tuple[str, int]:
        sha = hashlib.sha256(data).hexdigest()
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, Metadata={"sha256": sha})
        return sha, len(data)

    def put_file(self, key: str, path: Path) -> tuple[str, int]:
        source = Path(path)
        sha = hashlib.sha256()
        size = 0
        with source.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                sha.update(chunk); size += len(chunk)
        self.client.upload_file(
            str(source), self.bucket, key, ExtraArgs={"Metadata": {"sha256": sha.hexdigest()}}
        )
        return sha.hexdigest(), size

    def get_bytes(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def get_file(self, key: str, destination: Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(destination))
        return destination

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def presigned_get(self, key: str, expires_in: int = 300) -> str:
        return self.client.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires_in)


def make_storage(settings: Settings):
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return LocalStorage(Path(settings.local_storage_root), settings.artifact_signing_secret)
