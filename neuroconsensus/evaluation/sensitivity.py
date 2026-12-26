from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neuroconsensus.pipeline.extract_bids import ExtractionConfig, extract_bids_feature_table
from neuroconsensus.pipeline.modeling import train_study_model


@dataclass(frozen=True)
class SensitivityVariant:
    name: str
    extraction: ExtractionConfig
    exclude_feature_suffixes: tuple[str, ...] = ()


DEFAULT_SENSITIVITY_VARIANTS = (
    SensitivityVariant("primary", ExtractionConfig()),
    SensitivityVariant("car", ExtractionConfig(name="car", reference="car")),
    SensitivityVariant(
        "baseline-short", ExtractionConfig(name="baseline-short", baseline=(-30.0, -5.0))
    ),
    SensitivityVariant("onset-2s", ExtractionConfig(name="onset-2s", onset=(0.0, 2.0))),
    SensitivityVariant("spread-5s", ExtractionConfig(name="spread-5s", spread=(1.0, 5.0))),
    SensitivityVariant(
        "review-filter-3-50",
        ExtractionConfig(name="review-filter-3-50", highpass_hz=3.0, lowpass_hz=50.0),
    ),
    SensitivityVariant("highpass-4", ExtractionConfig(name="highpass-4", highpass_hz=4.0)),
    SensitivityVariant("artifact-6mad", ExtractionConfig(name="artifact-6mad", artifact_mad=6.0)),
    SensitivityVariant(
        "robust-normalization",
        ExtractionConfig(name="robust-normalization", robust_normalization=True),
    ),
    SensitivityVariant(
        "no-high-gamma", ExtractionConfig(name="no-high-gamma", enable_high_gamma=False)
    ),
    SensitivityVariant(
        "no-low-frequency",
        ExtractionConfig(name="no-low-frequency"),
        exclude_feature_suffixes=("delta_power_z", "theta_power_z", "alpha_power_z"),
    ),
)


def run_preprocessing_sensitivity(
    bids_root: str | Path,
    *,
    target: str = "onset",
    label_mode: str = "soft",
    algorithm: str = "elastic_net",
    variants: tuple[SensitivityVariant, ...] = DEFAULT_SENSITIVITY_VARIANTS,
    annotation_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Re-run extraction/modeling under prespecified defensible pipelines.

    Predictions are always outer patient-exclusive probabilities. Methodological instability is
    their standard deviation across variants and is never merged with bootstrap epistemic uncertainty.
    """
    key_cols = ["patient_id", "seizure_id", "electrode_id"]
    merged: pd.DataFrame | None = None
    failures: list[dict[str, str]] = []
    completed: list[str] = []
    for variant in variants:
        try:
            extract_kwargs = {"config": variant.extraction}
            if annotation_path is not None:
                extract_kwargs["annotation_path"] = annotation_path
            frame, _ = extract_bids_feature_table(bids_root, **extract_kwargs)
            model = train_study_model(
                frame,
                target=target,  # type: ignore[arg-type]
                label_mode=label_mode,  # type: ignore[arg-type]
                algorithm=algorithm,  # type: ignore[arg-type]
                preprocessing_version=variant.name,
                exclude_feature_suffixes=variant.exclude_feature_suffixes,
            )
            current = frame[key_cols].copy()
            current[f"prediction__{variant.name}"] = model.outer_probability
            if merged is None:
                merged = current
            else:
                merged = merged.merge(current, on=key_cols, how="inner", validate="one_to_one")
            completed.append(variant.name)
        except Exception as exc:
            failures.append({"configuration": variant.name, "error": str(exc)})
    if merged is None or len(completed) < 2:
        raise ValueError(f"fewer than two sensitivity configurations were estimable: {failures}")
    prediction_cols = [c for c in merged if c.startswith("prediction__")]
    values = merged[prediction_cols].to_numpy(float)
    merged["methodological_instability"] = np.std(values, axis=1, ddof=0)
    merged["prediction_range"] = np.max(values, axis=1) - np.min(values, axis=1)
    summary = {
        "target": target,
        "completed_configurations": completed,
        "failed_configurations": failures,
        "rows_compared": len(merged),
        "mean_methodological_instability": float(merged["methodological_instability"].mean()),
        "max_methodological_instability": float(merged["methodological_instability"].max()),
    }
    return merged, summary
