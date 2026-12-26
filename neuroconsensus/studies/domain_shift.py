from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neuroconsensus.pipeline.modeling import CORE_FEATURES


@dataclass(frozen=True)
class DomainShiftReport:
    source_dataset: str
    target_dataset: str
    feature_columns: tuple[str, ...]
    source_patients: int
    target_patients: int
    target_distance_mean: float
    target_distance_median: float
    target_distance_q95: float
    missing_feature_patterns: dict[str, int]
    acquisition_shift: dict[str, object]
    normalization_reference: str


def _feature_columns(source: pd.DataFrame, target: pd.DataFrame, prefix: str) -> list[str]:
    candidates = [f"{prefix}_{name}" for name in CORE_FEATURES]
    return [c for c in candidates if c in source.columns and c in target.columns]


def _summary_values(frame: pd.DataFrame, column: str) -> dict[str, object]:
    if column not in frame:
        return {"available": False}
    series = frame[column].dropna()
    if series.empty:
        return {"available": True, "nonmissing": 0}
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(float).to_numpy()
        return {
            "available": True, "nonmissing": int(len(vals)), "median": float(np.median(vals)),
            "q05": float(np.quantile(vals, .05)), "q95": float(np.quantile(vals, .95)),
        }
    counts = series.astype(str).value_counts().head(20)
    return {"available": True, "nonmissing": int(len(series)), "top_values": counts.to_dict()}


def compute_domain_shift(
    source: pd.DataFrame,
    target: pd.DataFrame,
    *,
    source_dataset: str,
    target_dataset: str,
    feature_prefix: str = "onset",
) -> tuple[pd.DataFrame, DomainShiftReport]:
    """Quantify source→target shift without fitting any statistic on the target distribution."""
    if source_dataset == target_dataset:
        raise ValueError("source and target datasets must differ")
    if "patient_id" not in source or "patient_id" not in target:
        raise ValueError("patient_id is required in source and target")
    cols = _feature_columns(source, target, feature_prefix)
    if len(cols) < 3:
        raise ValueError(f"fewer than three compatible {feature_prefix} core features are available")
    source_x = source[cols].to_numpy(float)
    target_x = target[cols].to_numpy(float)
    med = np.nanmedian(source_x, axis=0)
    mad = np.nanmedian(np.abs(source_x - med), axis=0)
    scale = 1.4826 * mad
    fallback = np.nanstd(source_x, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > np.finfo(float).eps), scale, fallback)
    if np.any(~np.isfinite(scale) | (scale <= np.finfo(float).eps)):
        bad = [cols[i] for i in np.where(~np.isfinite(scale) | (scale <= np.finfo(float).eps))[0]]
        raise ValueError(f"source reference has non-estimable scale for {bad}")
    finite = np.isfinite(target_x)
    standardized = (target_x - med) / scale
    standardized[~finite] = np.nan
    # Root-mean-square standardized distance is comparable despite sporadic missing compatible features.
    observed = finite.sum(axis=1)
    distance = np.sqrt(np.nansum(standardized ** 2, axis=1) / np.maximum(observed, 1))
    distance[observed == 0] = np.nan
    output = target[[c for c in ("patient_id", "seizure_id", "recording_id", "electrode_id") if c in target]].copy()
    output["source_robust_feature_distance"] = distance
    output["compatible_feature_count"] = observed
    patterns: dict[str, int] = {}
    for mask in ~finite:
        key = ",".join(c for c, missing in zip(cols, mask, strict=True) if missing) or "NONE"
        patterns[key] = patterns.get(key, 0) + 1
    acquisition: dict[str, object] = {}
    for column in ("sfreq", "device", "acquisition_system", "channel_count", "reference", "modality"):
        acquisition[column] = {
            "source": _summary_values(source, column),
            "target": _summary_values(target, column),
        }
    finite_distance = distance[np.isfinite(distance)]
    if finite_distance.size == 0:
        raise ValueError("target has no finite compatible feature rows")
    report = DomainShiftReport(
        source_dataset=source_dataset,
        target_dataset=target_dataset,
        feature_columns=tuple(cols),
        source_patients=int(source["patient_id"].astype(str).nunique()),
        target_patients=int(target["patient_id"].astype(str).nunique()),
        target_distance_mean=float(np.mean(finite_distance)),
        target_distance_median=float(np.median(finite_distance)),
        target_distance_q95=float(np.quantile(finite_distance, .95)),
        missing_feature_patterns=patterns,
        acquisition_shift=acquisition,
        normalization_reference="source-only median/MAD with source-only SD fallback; target distribution never fit",
    )
    return output, report
