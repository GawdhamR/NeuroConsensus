from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CompatibilityClass(StrEnum):
    EXACT_MULTI_RATER_ONSET_COMPATIBLE = "EXACT_MULTI_RATER_ONSET_COMPATIBLE"
    CONSENSUS_ONSET_COMPATIBLE = "CONSENSUS_ONSET_COMPATIBLE"
    APPROXIMATE_SOZ_COMPATIBLE = "APPROXIMATE_SOZ_COMPATIBLE"
    SPREAD_COMPATIBLE = "SPREAD_COMPATIBLE"
    RANKING_ONLY = "RANKING_ONLY"
    NOT_COMPATIBLE = "NOT_COMPATIBLE"


@dataclass(frozen=True)
class FrequencyBand:
    name: str
    low_hz: float
    high_hz: float


PRIMARY_BANDS = (
    FrequencyBand("delta_power_z", 1.0, 4.0),
    FrequencyBand("theta_power_z", 4.0, 8.0),
    FrequencyBand("alpha_power_z", 8.0, 13.0),
    FrequencyBand("beta_power_z", 13.0, 30.0),
    FrequencyBand("low_gamma_power_z", 30.0, 55.0),
    FrequencyBand("high_gamma_power_z", 65.0, 100.0),
)


def frequency_availability(
    sampling_frequency_hz: float,
    *,
    effective_lowpass_hz: float | None = None,
    nyquist_guard_fraction: float = 0.95,
) -> dict[str, bool]:
    if sampling_frequency_hz <= 0:
        raise ValueError("sampling frequency must be positive")
    defensible_high = sampling_frequency_hz / 2 * nyquist_guard_fraction
    if effective_lowpass_hz is not None:
        defensible_high = min(defensible_high, effective_lowpass_hz)
    return {band.name: band.high_hz <= defensible_high for band in PRIMARY_BANDS}


def compare_feature_schema(required: list[str], available: list[str]) -> dict:
    missing = sorted(set(required) - set(available))
    extra = sorted(set(available) - set(required))
    return {"compatible": not missing, "missing": missing, "extra": extra}


class ModelProfile(StrEnum):
    NC_ONSET_530_FULL = "NC-ONSET-530-FULL"
    NC_ONSET_CROSSCOHORT_CORE = "NC-ONSET-CROSSCOHORT-CORE"
    NC_SPREAD_530 = "NC-SPREAD-530"
    NC_INTERICTAL_SOZ = "NC-INTERICTAL-SOZ"


class DatasetTaskCompatibilityError(ValueError):
    def __init__(self, dataset_key: str, model_profile: str, codes: tuple[str, ...], message: str) -> None:
        self.dataset_key = dataset_key
        self.model_profile = model_profile
        self.codes = codes
        super().__init__(f"{'/'.join(codes)}: {message}")


def require_model_profile_compatibility(dataset_key: str, model_profile: str, *, registry=None) -> None:
    """Fail closed when a model's scientific task does not match the target dataset semantics."""
    from neuroconsensus.data_sources.registry import load_registry

    registry = registry or load_registry()
    entry = registry.get(dataset_key)
    if model_profile in entry.supported_model_profiles:
        return
    codes = ("MODEL_SCHEMA_MISMATCH",)
    if model_profile in {
        ModelProfile.NC_ONSET_530_FULL.value,
        ModelProfile.NC_ONSET_CROSSCOHORT_CORE.value,
        ModelProfile.NC_SPREAD_530.value,
    } and entry.primary_task_compatibility == "INTERICTAL_SOZ_ONLY":
        codes = ("MISSING_UEO", "MODEL_SCHEMA_MISMATCH")
    raise DatasetTaskCompatibilityError(
        dataset_key,
        model_profile,
        codes,
        f"{dataset_key} declares primary_task_compatibility={entry.primary_task_compatibility!r}; "
        f"supported model profiles are {entry.supported_model_profiles or ['NONE']}",
    )
