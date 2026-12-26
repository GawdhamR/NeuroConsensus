from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neuroconsensus.features.spectral import spectral_features
from neuroconsensus.features.time_domain import time_features
from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.pipeline.extract_bids import _usable_channel_indices
from neuroconsensus.preprocessing.core import bandpass_filter, bipolar_reference, notch_filter, signal_quality
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs

_SUPPORTED = (".edf", ".bdf", ".vhdr", ".set")
_FEATURES = (
    "line_length", "rms", "variance", "delta_power", "theta_power", "alpha_power",
    "beta_power", "low_gamma_power", "spectral_entropy",
)


@dataclass(frozen=True)
class InterictalExtractionSummary:
    patients: int
    recordings: int
    bipolar_rows: int
    excluded_recordings: tuple[dict[str, str], ...]
    normalization: str
    window_seconds: float


def _robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad <= np.finfo(float).eps:
        sd = np.nanstd(values)
        if not np.isfinite(sd) or sd <= np.finfo(float).eps:
            return np.zeros_like(values)
        return (values - np.nanmean(values)) / sd
    # 1.4826 makes MAD comparable to standard deviation under a Gaussian reference.
    return (values - median) / (1.4826 * mad)


def _patient_id(path: Path, root: Path) -> str:
    for part in path.relative_to(root).parts:
        if part.startswith("sub-"):
            return part
    raise ValueError(f"recording is outside a BIDS subject directory: {path}")


def _recording_id(path: Path) -> str:
    name = path.name
    for ext in _SUPPORTED:
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


def discover_interictal_recordings(root: str | Path) -> list[Path]:
    """Discover only recordings whose BIDS path explicitly identifies an interictal task.

    The function deliberately does not infer 'interictal' from absence of seizure events.
    """
    root = Path(root)
    recordings: list[Path] = []
    for path in sorted(root.rglob("*_ieeg.*")):
        if path.suffix.lower() not in _SUPPORTED:
            continue
        lower = str(path.relative_to(root)).lower()
        if "task-interictal" in lower or "interictalawake" in lower or "interictalasleep" in lower:
            recordings.append(path)
    if not recordings:
        raise ValueError("no recording is explicitly identified as interictal in its BIDS path")
    return recordings


def extract_interictal_soz_feature_table(
    root: str | Path,
    *,
    window_seconds: float = 60.0,
    start_seconds: float = 5.0,
    highpass_hz: float = 1.0,
    lowpass_hz: float = 100.0,
    line_frequency_hz: float = 60.0,
) -> tuple[pd.DataFrame, InterictalExtractionSummary]:
    """Extract a dedicated interictal SOZ-ranking representation.

    This is intentionally NOT the R1 ictal onset representation. For each explicitly interictal
    recording, a deterministic bounded segment is filtered and longitudinally bipolar-referenced.
    Absolute time/spectral features are computed per bipolar derivation and then robustly normalized
    across derivations *within that recording*. No target labels and no target-dataset distribution
    are used in this normalization.
    """
    root = Path(root)
    rows: list[dict] = []
    excluded: list[dict[str, str]] = []
    used_recordings = 0
    for recording in discover_interictal_recordings(root):
        try:
            raw = load_recording(recording, preload=False)
            sfreq = float(raw.info["sfreq"])
            start = int(round(start_seconds * sfreq))
            stop = min(raw.n_times, start + int(round(window_seconds * sfreq)))
            if stop - start < int(round(min(10.0, window_seconds) * sfreq)):
                raise ValueError("interictal recording does not contain the required bounded analysis window")
            names = list(raw.ch_names)
            good_indices = _usable_channel_indices(root, str(recording.relative_to(root)), raw)
            if len(good_indices) < 2:
                raise ValueError("insufficient good neural channels")
            data = raw.get_data(picks=good_indices, start=start, stop=stop)
            good_names = [names[i] for i in good_indices]
            pairs = longitudinal_bipolar_pairs(good_names)
            if not pairs:
                raise ValueError("no valid longitudinal bipolar pairs")
            name_to_idx = {name: i for i, name in enumerate(good_names)}
            cap = min(lowpass_hz, sfreq / 2.0 - 1.0)
            if cap <= highpass_hz:
                raise ValueError(f"unsupported sampling frequency {sfreq:g} Hz")
            filtered = np.vstack([
                bandpass_filter(notch_filter(x, sfreq, line_frequency_hz), sfreq, highpass_hz, cap)
                for x in data
            ])
            derived = bipolar_reference(filtered, [(name_to_idx[a], name_to_idx[b]) for _, a, b in pairs])
            feature_rows: list[dict[str, float]] = []
            valid_pairs: list[tuple[str, str, str]] = []
            for idx, pair in enumerate(pairs):
                quality = signal_quality(derived[idx])
                if not quality.finite or quality.flatline:
                    continue
                tf = time_features(derived[idx])
                sf = spectral_features(derived[idx], sfreq, lowpass_hz=cap)
                feature_rows.append({
                    "line_length": float(tf["line_length"]),
                    "rms": float(tf["rms"]),
                    "variance": float(tf["variance"]),
                    "delta_power": float(sf["delta_power"]),
                    "theta_power": float(sf["theta_power"]),
                    "alpha_power": float(sf["alpha_power"]),
                    "beta_power": float(sf["beta_power"]),
                    "low_gamma_power": float(sf["low_gamma_power"]),
                    "spectral_entropy": float(sf["spectral_entropy"]),
                    "signal_quality": float(quality.score),
                })
                valid_pairs.append(pair)
            if len(feature_rows) < 2:
                raise ValueError("fewer than two usable bipolar derivations")
            matrix = pd.DataFrame(feature_rows)
            for feature in _FEATURES:
                matrix[f"interictal_{feature}_z"] = _robust_z(matrix[feature].to_numpy(float))
            patient = _patient_id(recording, root)
            record_id = _recording_id(recording)
            for i, pair in enumerate(valid_pairs):
                rows.append({
                    "patient_id": patient,
                    "recording_id": record_id,
                    "seizure_id": record_id,
                    "electrode_id": pair[0],
                    "anode_contact": pair[1],
                    "cathode_contact": pair[2],
                    "source_recording": str(recording.relative_to(root)),
                    "sfreq": sfreq,
                    "signal_quality_interictal": float(matrix.loc[i, "signal_quality"]),
                    "interictal_normalization": "within-recording robust median/MAD across bipolar derivations",
                    **{f"interictal_{feature}_z": float(matrix.loc[i, f"interictal_{feature}_z"]) for feature in _FEATURES},
                })
            used_recordings += 1
        except Exception as exc:
            excluded.append({"recording": str(recording.relative_to(root)), "reason": str(exc)})
    if not rows:
        reasons = "; ".join(x["reason"] for x in excluded[:3])
        raise ValueError(f"no interictal recordings were extractable: {reasons}")
    frame = pd.DataFrame(rows)
    return frame, InterictalExtractionSummary(
        patients=int(frame["patient_id"].nunique()),
        recordings=used_recordings,
        bipolar_rows=len(frame),
        excluded_recordings=tuple(excluded),
        normalization="within-recording robust median/MAD across bipolar derivations; no clinical labels used",
        window_seconds=window_seconds,
    )
