"""Evidence-grade real-data source acquisition and provenance utilities."""

from .base import (
    AcquisitionCancelled,
    ChecksumMismatch,
    CompletionStatus,
    DataSourceError,
    ExternalToolUnavailable,
    LicenseGateError,
    SourceUnavailable,
    VersionMismatch,
)
from .registry import DataSourceRegistry, DatasetSourceEntry, load_registry

__all__ = [
    "AcquisitionCancelled",
    "ChecksumMismatch",
    "CompletionStatus",
    "DataSourceError",
    "DataSourceRegistry",
    "DatasetSourceEntry",
    "ExternalToolUnavailable",
    "LicenseGateError",
    "SourceUnavailable",
    "VersionMismatch",
    "load_registry",
]
