from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any


class ResourceClassification(StrEnum):
    RAW_DATA_COHORT = "RAW_DATA_COHORT"
    DERIVATIVE_DATASET = "DERIVATIVE_DATASET"
    CODE_ONLY_RESOURCE = "CODE_ONLY_RESOURCE"
    MIXED_RESOURCE = "MIXED_RESOURCE"
    UNRESOLVED = "UNRESOLVED"


RAW_SIGNAL_SUFFIXES = {
    ".edf", ".bdf", ".vhdr", ".eeg", ".set", ".fif", ".nwb", ".trc", ".ns2", ".ns3", ".ns4", ".ns5", ".ns6",
}
CODE_SUFFIXES = {".py", ".ipynb", ".r", ".m", ".sh", ".jl"}
DERIVATIVE_SUFFIXES = {
    ".npy", ".npz", ".pt", ".pth", ".pkl", ".joblib", ".h5", ".hdf5", ".onnx", ".ckpt",
}
METADATA_SUFFIXES = {".json", ".tsv", ".csv", ".txt", ".md", ".yaml", ".yml"}


@dataclass(frozen=True)
class AssetSummary:
    path: str
    size_bytes: int | None
    content_type: str | None


def _candidate_path(obj: dict[str, Any]) -> str | None:
    for key in ("path", "relativePath", "assetPath", "filename", "fileName", "name"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().replace("\\", "/")
    return None


def _candidate_size(obj: dict[str, Any]) -> int | None:
    for key in ("size", "sizeBytes", "bytes", "fileSize"):
        value = obj.get(key)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    return None


def flatten_assets(payload: Any) -> list[AssetSummary]:
    """Extract asset-like records from Pennsieve API responses without depending on one response shape."""
    found: dict[str, AssetSummary] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            path = _candidate_path(value)
            if path and PurePosixPath(path).suffix:
                found.setdefault(
                    path,
                    AssetSummary(path, _candidate_size(value), value.get("contentType") or value.get("mimeType")),
                )
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload)
    return sorted(found.values(), key=lambda item: item.path)


def classify_assets(assets: list[AssetSummary]) -> dict[str, Any]:
    suffixes = [PurePosixPath(a.path.lower()).suffix for a in assets]
    raw = [a.path for a, s in zip(assets, suffixes, strict=True) if s in RAW_SIGNAL_SUFFIXES]
    code = [a.path for a, s in zip(assets, suffixes, strict=True) if s in CODE_SUFFIXES]
    derivatives = [a.path for a, s in zip(assets, suffixes, strict=True) if s in DERIVATIVE_SUFFIXES]
    metadata = [a.path for a, s in zip(assets, suffixes, strict=True) if s in METADATA_SUFFIXES]

    if raw and (code or derivatives):
        classification = ResourceClassification.MIXED_RESOURCE
    elif raw:
        classification = ResourceClassification.RAW_DATA_COHORT
    elif derivatives:
        classification = ResourceClassification.DERIVATIVE_DATASET if not code else ResourceClassification.MIXED_RESOURCE
    elif code:
        classification = ResourceClassification.CODE_ONLY_RESOURCE
    else:
        classification = ResourceClassification.UNRESOLVED

    return {
        "classification": classification.value,
        "asset_count": len(assets),
        "raw_signal_asset_count": len(raw),
        "code_asset_count": len(code),
        "derivative_asset_count": len(derivatives),
        "metadata_asset_count": len(metadata),
        "raw_signal_examples": raw[:20],
        "code_examples": code[:20],
        "derivative_examples": derivatives[:20],
        "unresolved": classification is ResourceClassification.UNRESOLVED,
    }
