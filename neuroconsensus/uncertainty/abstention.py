from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AbstentionCode(StrEnum):
    # Canonical R1 codes. These names are persisted and form part of the public API.
    NO_VALIDATED_MODEL = "NO_VALIDATED_MODEL"
    MODEL_SCHEMA_MISMATCH = "MODEL_SCHEMA_MISMATCH"
    UNSUPPORTED_SAMPLING_FREQUENCY = "UNSUPPORTED_SAMPLING_FREQUENCY"
    MISSING_REQUIRED_FREQUENCY_BAND = "MISSING_REQUIRED_FREQUENCY_BAND"
    POOR_SIGNAL_QUALITY = "POOR_SIGNAL_QUALITY"
    INSUFFICIENT_BASELINE = "INSUFFICIENT_BASELINE"
    INSUFFICIENT_USABLE_CHANNELS = "INSUFFICIENT_USABLE_CHANNELS"
    MISSING_UEO = "MISSING_UEO"
    MISSING_REQUIRED_METADATA = "MISSING_REQUIRED_METADATA"
    HIGH_EPISTEMIC_UNCERTAINTY = "HIGH_EPISTEMIC_UNCERTAINTY"
    OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
    PREPROCESSING_INSTABILITY = "PREPROCESSING_INSTABILITY"
    NON_ESTIMABLE_FOLD = "NON_ESTIMABLE_FOLD"
    UNKNOWN_COORDINATE_SPACE = "UNKNOWN_COORDINATE_SPACE"
    DATASET_INTEGRITY_FAILURE = "DATASET_INTEGRITY_FAILURE"

    # Backward-compatible aliases for Production 1.0.0 persisted values/call sites.
    INSUFFICIENT_USABLE_ELECTRODES = "INSUFFICIENT_USABLE_CHANNELS"
    INSUFFICIENT_MODEL_COMPATIBILITY = "MODEL_SCHEMA_MISMATCH"
    UNSTABLE_PREPROCESSING = "PREPROCESSING_INSTABILITY"
    MISSING_VALIDATED_MODEL = "NO_VALIDATED_MODEL"
    INVALID_FEATURE_SCHEMA = "MODEL_SCHEMA_MISMATCH"
    NON_ESTIMABLE_MODEL_FOLD = "NON_ESTIMABLE_FOLD"



@dataclass(frozen=True)
class AbstentionDecision:
    abstain: bool
    reasons: tuple[AbstentionCode, ...]


def decide_abstention(*, epistemic: float, epistemic_threshold: float, ood: bool, signal_quality: float, signal_quality_threshold: float, instability: float, instability_threshold: float, metadata_ok: bool = True, model_ok: bool = True, feature_schema_ok: bool = True) -> AbstentionDecision:
    reasons: list[AbstentionCode] = []
    if epistemic > epistemic_threshold:
        reasons.append(AbstentionCode.HIGH_EPISTEMIC_UNCERTAINTY)
    if ood:
        reasons.append(AbstentionCode.OUT_OF_DISTRIBUTION)
    if signal_quality < signal_quality_threshold:
        reasons.append(AbstentionCode.POOR_SIGNAL_QUALITY)
    if instability > instability_threshold:
        reasons.append(AbstentionCode.PREPROCESSING_INSTABILITY)
    if not metadata_ok:
        reasons.append(AbstentionCode.MISSING_REQUIRED_METADATA)
    if not model_ok:
        reasons.append(AbstentionCode.NO_VALIDATED_MODEL)
    if not feature_schema_ok:
        reasons.append(AbstentionCode.MODEL_SCHEMA_MISMATCH)
    return AbstentionDecision(bool(reasons), tuple(reasons))
