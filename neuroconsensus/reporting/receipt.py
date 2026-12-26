from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AnalysisReceipt:
    dataset_fingerprint: str
    config_sha256: str
    model_version: str
    code_version: str
    seed: int
    feature_schema: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_config_hash(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class R1AnalysisReceipt:
    """Immutable receipt envelope for a real-data scientific run.

    Values are deliberately explicit rather than inferred from a notebook or report so a rerun can
    detect data, dependency, fold, calibration, OOD-reference, and artifact drift.
    """

    receipt_version: int
    operation: str
    dataset_fingerprints: dict[str, str]
    dataset_versions: dict[str, str]
    source_dois: dict[str, str | None]
    licenses: dict[str, str]
    code_commit: str | None
    code_version: str
    container_digest: str | None
    python_version: str
    dependency_lock_sha256: str | None
    library_versions: dict[str, str]
    preprocessing_config: dict[str, Any]
    feature_config: dict[str, Any]
    model_config: dict[str, Any]
    fold_assignments_sha256: str | None
    seed: int
    calibration_config: dict[str, Any]
    abstention_thresholds: dict[str, float]
    ood_reference: dict[str, Any]
    started_at: str
    ended_at: str
    generated_artifact_hashes: dict[str, str]
    protocol_version: str
    protocol_deviations: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def runtime_environment(repo_root: Path | None = None) -> dict[str, Any]:
    """Capture reproducibility-critical runtime facts without inventing unavailable values."""
    import importlib.metadata
    import os
    import platform
    import subprocess
    import sys

    root = Path(repo_root or Path.cwd()).resolve()
    versions: dict[str, str] = {}
    for distribution in ("numpy", "scipy", "pandas", "scikit-learn", "mne", "mne-bids"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "NOT_INSTALLED"
    commit: str | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False, timeout=5
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    lock_hash: str | None = None
    lock_path: str | None = None
    for candidate in (root / "uv.lock", root / "requirements.lock", root / "requirements.txt"):
        if candidate.exists():
            lock_hash = sha256_file(candidate)
            lock_path = str(candidate)
            break
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "library_versions": versions,
        "code_commit": commit,
        "container_digest": os.getenv("NEUROCONSENSUS_CONTAINER_DIGEST") or None,
        "dependency_lock_sha256": lock_hash,
        "dependency_lock_path": lock_path,
    }


def artifact_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in paths.items() if path.exists() and path.is_file()}
