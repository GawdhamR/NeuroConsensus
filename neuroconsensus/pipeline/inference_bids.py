from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from neuroconsensus.features.extractor import baseline_normalized_contact_features
from neuroconsensus.features.geometry import adjacency_from_distance, pairwise_distances_mm
from neuroconsensus.features.network import (
    amplitude_envelope_correlation,
    node_strength,
    phase_locking_value,
)
from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.pipeline.extract_bids import (
    ExtractionConfig,
    ExtractionSummary,
    _electrode_coordinates,
    _label_fields,
    _pair_midpoint,
    _usable_channel_indices,
    _verified_pairs,
)
from neuroconsensus.preprocessing.core import (
    bandpass_filter,
    baseline_noise_outliers,
    bipolar_reference,
    common_average_reference,
    notch_filter,
    signal_quality,
)
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs
from neuroconsensus.preprocessing.windows import segment_analysis_windows


@dataclass(frozen=True)
class InferenceCase:
    patient_id: str
    seizure_id: str
    recording: str
    ueo_s: float
    seizure_type: str = "unknown"
    seizure_id_provenance: str = "source seizure_id"


def _subject_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    raise ValueError(f"cannot derive BIDS subject from {path}")


def _recording_for_events(events_path: Path) -> Path:
    name = events_path.name
    if not name.endswith("_events.tsv"):
        raise ValueError("events sidecar filename is not BIDS-compatible")
    prefix = name[: -len("_events.tsv")]
    candidates = [events_path.with_name(f"{prefix}_ieeg{ext}") for ext in (".vhdr", ".edf", ".bdf", ".set")]
    matches = [p for p in candidates if p.exists()]
    if len(matches) != 1:
        raise ValueError(f"events sidecar must map to exactly one supported iEEG recording: {events_path}")
    return matches[0]


def _event_text(row: dict[str, str]) -> str:
    return " ".join(
        str(row.get(key) or "").strip()
        for key in ("trial_type", "event_type", "description", "value")
        if str(row.get(key) or "").strip()
    ).lower()


def _is_explicit_ueo_event(row: dict[str, str]) -> bool:
    """Return True only for an explicit electrographic/EEG seizure-onset marker.

    OpenNeuro epilepsy cohorts do not share one event vocabulary.  Examples observed in the pinned
    snapshots include ``sz onset`` (ds004100) and ``SZ EVENT # (EEG SZ)`` (ds003029).  Offset/end,
    post-ictal, and clinical-only markers are excluded.  The logic is intentionally conservative:
    ambiguous recordings are rejected rather than assigned an onset heuristically.
    """
    text = _event_text(row)
    if not text:
        return False
    if any(token in text for token in ("offset", "electrographic end", "eeg end", "post ictal", "post-ictal")):
        return False
    if "clinical onset" in text and not any(token in text for token in ("eeg", "electrographic")):
        return False
    if re.search(r"\b(?:sz|seizure|ictal)\s+onset\b", text):
        return True
    if re.search(r"\beeg\s+(?:sz|seizure)\b", text):
        return True
    if "electrographic onset" in text or "eeg onset" in text:
        return True
    if "sz event" in text and "eeg sz" in text:
        return True
    # Canonical BIDS fixtures and some sources encode a single seizure row as trial_type=seizure
    # with a source-provided seizure_id. The row onset is then an explicit source event time, not a
    # signal-derived heuristic. Generic unlabeled "seizure" rows without an identifier remain rejected.
    return bool(text.strip() == "seizure" and str(row.get("seizure_id") or "").strip())


def discover_inference_cases(root: str | Path) -> list[InferenceCase]:
    """Derive research-inference cases from explicit source EEG seizure-event markers.

    A source-provided ``seizure_id`` is used when present.  Some pinned OpenNeuro cohorts contain one
    unambiguous EEG seizure-onset marker per recording but no seizure identifier.  In that situation
    NeuroConsensus creates a deterministic *internal event key* from the BIDS events filename and
    source row number.  This key is provenance, not a fabricated clinical/seizure label.  More than
    one onset marker without source identifiers is ambiguous and fails closed.
    """
    root = Path(root)
    cases: list[InferenceCase] = []
    seen: set[tuple[str, str]] = set()
    for events in sorted(root.rglob("*_events.tsv")):
        recording = _recording_for_events(events)
        table = pd.read_csv(events, sep="\t", dtype=str).fillna("")
        if "onset" not in table.columns:
            continue
        rows = table.to_dict(orient="records")
        candidates = [(idx, row) for idx, row in enumerate(rows) if _is_explicit_ueo_event(row)]
        if not candidates:
            continue
        has_source_ids = "seizure_id" in table.columns and any(
            str(row.get("seizure_id") or "").strip() for _, row in candidates
        )
        if not has_source_ids and len(candidates) != 1:
            raise ValueError(
                f"{events}: {len(candidates)} EEG seizure-onset markers are present without seizure_id; "
                "recording-to-seizure mapping is ambiguous"
            )
        for idx, row in candidates:
            source_id = str(row.get("seizure_id") or "").strip()
            if has_source_ids and not source_id:
                raise ValueError(f"{events}: mixed missing/present seizure_id values among EEG onset rows")
            if source_id:
                seizure_id = source_id
                id_provenance = "source events.tsv seizure_id"
            else:
                stem = events.name[: -len("_events.tsv")]
                seizure_id = f"event-{stem}-row{idx + 2}"
                id_provenance = "deterministic internal event key from source events.tsv filename and row"
            onset_raw = str(row.get("onset") or "").strip()
            if not onset_raw or onset_raw.lower() == "n/a":
                raise ValueError(f"seizure event {seizure_id} is missing required EEG onset timing")
            try:
                ueo_s = float(onset_raw)
            except ValueError as exc:
                raise ValueError(f"seizure event {seizure_id} has invalid onset {onset_raw!r}") from exc
            if not np.isfinite(ueo_s) or ueo_s < 0:
                raise ValueError(f"seizure event {seizure_id} has invalid onset {onset_raw!r}")
            patient_id = _subject_from_path(events.relative_to(root))
            key = (patient_id, seizure_id)
            if key in seen:
                raise ValueError(f"duplicate inference case {patient_id}/{seizure_id}")
            seen.add(key)
            cases.append(
                InferenceCase(
                    patient_id=patient_id,
                    seizure_id=seizure_id,
                    recording=str(recording.relative_to(root)),
                    ueo_s=ueo_s,
                    seizure_type=str(row.get("seizure_type") or row.get("trial_type") or "unknown") or "unknown",
                    seizure_id_provenance=id_provenance,
                )
            )
    if not cases:
        raise ValueError("no explicit EEG/electrographic seizure-onset events are available for inference")
    return cases


def extract_bids_inference_feature_table(
    root: str | Path,
    *,
    config: ExtractionConfig | None = None,
) -> tuple[pd.DataFrame, ExtractionSummary]:
    """Extract label-free features for a new deidentified research case.

    This uses the same deterministic preprocessing/features as labeled extraction but leaves all
    expert-label fields unavailable. It is intended only for inference with a previously validated,
    schema-compatible model; it never trains on the new case.
    """
    root = Path(root)
    cfg = config or ExtractionConfig()
    rows: list[dict] = []
    excluded: list[dict[str, str]] = []
    excluded_channels: list[dict[str, str]] = []
    for case in discover_inference_cases(root):
        try:
            raw = load_recording(root / case.recording, preload=True)
            sfreq = float(raw.info["sfreq"])
            channel_names = list(raw.ch_names)
            data = raw.get_data()
            good_indices, channel_reasons = _usable_channel_indices(root, case.recording, raw)
            excluded_channels.extend({"patient_id": case.patient_id, "seizure_id": case.seizure_id, **r} for r in channel_reasons)
            if len(good_indices) < 2:
                raise ValueError("insufficient good neural channels")
            data = data[good_indices]
            good_names = [channel_names[i] for i in good_indices]
            pairs = _verified_pairs(root, case.recording, good_names)
            verified_names = {pair[0] for pair in pairs}
            excluded_channels.extend(
                {"patient_id": case.patient_id, "seizure_id": case.seizure_id, "channel_name": name,
                 "reason": "UNVERIFIED_ELECTRODE_CONTACT"}
                for name, _, _ in longitudinal_bipolar_pairs(good_names) if name not in verified_names
            )
            if not pairs:
                raise ValueError("no valid longitudinal bipolar pairs")
            coords = _electrode_coordinates(root, case.patient_id)
            name_to_index = {name: i for i, name in enumerate(good_names)}
            filtered = np.vstack([
                bandpass_filter(
                    notch_filter(x, sfreq, cfg.line_frequency_hz),
                    sfreq,
                    cfg.highpass_hz,
                    cfg.lowpass_hz,
                )
                for x in data
            ])
            derived = bipolar_reference(
                filtered,
                [(name_to_index[a], name_to_index[b]) for _, a, b in pairs],
            )
            if cfg.reference == "car":
                derived = common_average_reference(derived)
            windows = segment_analysis_windows(
                derived,
                sfreq,
                round(case.ueo_s * sfreq),
                baseline=cfg.baseline,
                onset=cfg.onset,
                spread=cfg.spread,
            )
            noisy_pairs = baseline_noise_outliers(windows.baseline, threshold_mad=cfg.artifact_mad)
            baseline_aec = node_strength(amplitude_envelope_correlation(windows.baseline))
            onset_aec = node_strength(amplitude_envelope_correlation(windows.onset))
            spread_aec = node_strength(amplitude_envelope_correlation(windows.spread))
            baseline_plv = node_strength(phase_locking_value(windows.baseline))
            onset_plv = node_strength(phase_locking_value(windows.onset))
            spread_plv = node_strength(phase_locking_value(windows.spread))
            for idx, pair in enumerate(pairs):
                channel_name = pair[0]
                baseline_quality = signal_quality(windows.baseline[idx])
                onset_quality = signal_quality(windows.onset[idx])
                spread_quality = signal_quality(windows.spread[idx])
                if idx in noisy_pairs:
                    excluded_channels.append({"patient_id": case.patient_id, "seizure_id": case.seizure_id,
                                              "channel_name": channel_name, "reason": "ABNORMALLY_NOISY_BASELINE"})
                    continue
                if not baseline_quality.finite or baseline_quality.flatline:
                    excluded_channels.append({"patient_id": case.patient_id, "seizure_id": case.seizure_id,
                                              "channel_name": channel_name,
                                              "reason": "NON_FINITE_BASELINE" if not baseline_quality.finite else "FLAT_BASELINE"})
                    continue
                if onset_quality.saturation_fraction > 0.01 or baseline_quality.saturation_fraction > 0.01:
                    excluded_channels.append({"patient_id": case.patient_id, "seizure_id": case.seizure_id,
                                              "channel_name": channel_name, "reason": "SATURATED_SIGNAL"})
                    continue
                onset_features = baseline_normalized_contact_features(
                    windows.baseline[idx], windows.onset[idx], sfreq=sfreq,
                    lowpass_hz=cfg.lowpass_hz, artifact_mad=cfg.artifact_mad,
                    min_baseline_windows=cfg.min_baseline_windows,
                    robust_normalization=cfg.robust_normalization,
                )
                spread_features = baseline_normalized_contact_features(
                    windows.baseline[idx], windows.spread[idx], sfreq=sfreq,
                    lowpass_hz=cfg.lowpass_hz, artifact_mad=cfg.artifact_mad,
                    min_baseline_windows=cfg.min_baseline_windows,
                    robust_normalization=cfg.robust_normalization,
                )
                if not cfg.enable_high_gamma:
                    for features in (onset_features, spread_features):
                        features["high_gamma_power_z"] = float("nan")
                        features["high_gamma_available"] = False
                row = {
                    "patient_id": case.patient_id,
                    "seizure_id": case.seizure_id,
                    "seizure_type": case.seizure_type,
                    "electrode_id": channel_name,
                    "anode_contact": pair[1],
                    "cathode_contact": pair[2],
                    "sfreq": sfreq,
                    "consensus_ueo_s": case.ueo_s,
                    "seizure_id_provenance": case.seizure_id_provenance,
                    "spread_time_s": float("nan"),
                    "source_recording": case.recording,
                    "preprocessing_configuration": cfg.name,
                    "signal_quality_baseline": baseline_quality.score,
                    "signal_quality_onset": onset_quality.score,
                    "signal_quality_spread": spread_quality.score,
                    "onset_aec_node_strength_change": float(onset_aec[idx] - baseline_aec[idx]),
                    "spread_aec_node_strength_change": float(spread_aec[idx] - baseline_aec[idx]),
                    "onset_plv_node_strength_change": float(onset_plv[idx] - baseline_plv[idx]),
                    "spread_plv_node_strength_change": float(spread_plv[idx] - baseline_plv[idx]),
                    **_label_fields([], "onset"),
                    **_label_fields([], "spread"),
                    "onset_annotator_labels_json": "{}",
                    "spread_annotator_labels_json": "{}",
                }
                midpoint = _pair_midpoint(pair, coords)
                if midpoint is None:
                    row.update({"x_mm": float("nan"), "y_mm": float("nan"), "z_mm": float("nan")})
                else:
                    row.update({"x_mm": midpoint[0], "y_mm": midpoint[1], "z_mm": midpoint[2]})
                row.update({f"onset_{key}": value for key, value in onset_features.items()})
                row.update({f"spread_{key}": value for key, value in spread_features.items()})
                rows.append(row)
        except Exception as exc:
            excluded.append({"patient_id": case.patient_id, "seizure_id": case.seizure_id, "reason": str(exc)})
    if not rows:
        reasons = "; ".join(x["reason"] for x in excluded[:3])
        raise ValueError(f"no unlabeled inference cases were extractable: {reasons}")
    frame = pd.DataFrame(rows)
    frame["geometry_distance_to_centroid_mm"] = np.nan
    frame["geometry_nearest_neighbor_mm"] = np.nan
    frame["geometry_adjacency_degree"] = np.nan
    for _, idxs in frame.groupby(["patient_id", "seizure_id"], sort=False).groups.items():
        idx_list = list(idxs)
        coords_arr = frame.loc[idx_list, ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        finite = np.isfinite(coords_arr).all(axis=1)
        if finite.sum() < 2:
            continue
        valid_indices = np.asarray(idx_list, dtype=object)[finite].tolist()
        valid_coords = coords_arr[finite]
        centroid = valid_coords.mean(axis=0)
        distances = pairwise_distances_mm(valid_coords)
        np.fill_diagonal(distances, np.inf)
        adjacency = adjacency_from_distance(valid_coords, max_distance_mm=12.0)
        frame.loc[valid_indices, "geometry_distance_to_centroid_mm"] = np.linalg.norm(valid_coords - centroid, axis=1)
        frame.loc[valid_indices, "geometry_nearest_neighbor_mm"] = np.min(distances, axis=1)
        frame.loc[valid_indices, "geometry_adjacency_degree"] = adjacency.sum(axis=1)
    return frame, ExtractionSummary(
        patients=frame["patient_id"].nunique(),
        seizures=frame[["patient_id", "seizure_id"]].drop_duplicates().shape[0],
        bipolar_rows=len(frame),
        excluded_seizures=tuple(excluded),
        excluded_channels=tuple(excluded_channels),
        configuration=cfg.name,
    )
