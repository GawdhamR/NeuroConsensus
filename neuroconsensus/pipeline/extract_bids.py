from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from neuroconsensus.features.extractor import baseline_normalized_contact_features
from neuroconsensus.features.geometry import adjacency_from_distance, pairwise_distances_mm
from neuroconsensus.features.network import (
    amplitude_envelope_correlation,
    node_strength,
    phase_locking_value,
)
from neuroconsensus.io.annotation_contract import ExpertDecision, load_annotation_contract
from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.labels.core import derive_vote_labels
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
class ExtractionConfig:
    name: str = "primary-100hz-v1"
    line_frequency_hz: float = 60.0
    highpass_hz: float = 1.0
    lowpass_hz: float = 100.0
    reference: Literal["bipolar", "car"] = "bipolar"
    baseline: tuple[float, float] = (-60.0, -10.0)
    onset: tuple[float, float] = (0.0, 1.0)
    spread: tuple[float, float] = (1.0, 10.0)
    artifact_mad: float = 8.0
    min_baseline_windows: int = 20
    robust_normalization: bool = False
    enable_high_gamma: bool = True
    compute_connectivity: bool = True
    compute_spread: bool = True
    filter_workers: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.filter_workers, bool) or not isinstance(self.filter_workers, int) or not 1 <= self.filter_workers <= 8:
            raise ValueError("filter_workers must be an integer between 1 and 8")


@dataclass(frozen=True)
class ExtractionSummary:
    patients: int
    seizures: int
    bipolar_rows: int
    excluded_seizures: tuple[dict[str, str], ...]
    excluded_channels: tuple[dict[str, str], ...] = ()
    configuration: str = "primary-100hz-v1"


def _filter_channels(data: np.ndarray, sfreq: float, cfg: ExtractionConfig) -> np.ndarray:
    """Preserve channel order and exact per-channel filtering across worker counts."""
    def apply_filter(channel: np.ndarray) -> np.ndarray:
        return bandpass_filter(
            notch_filter(channel, sfreq, cfg.line_frequency_hz),
            sfreq, cfg.highpass_hz, cfg.lowpass_hz,
        )

    if cfg.filter_workers == 1:
        return np.vstack([apply_filter(channel) for channel in data])
    with ThreadPoolExecutor(max_workers=cfg.filter_workers) as executor:
        return np.vstack(list(executor.map(apply_filter, data)))


def _validate_spread_alignment(decisions: list[ExpertDecision], cfg: ExtractionConfig) -> str:
    """Reject observed interval labels that do not describe the extracted interval.

    Old generic contracts supplied only a descriptive point timestamp. Preserve their
    compatibility explicitly, without claiming that those timestamps validate an interval.
    Source-native contact annotations require the full interval contract.
    """
    observed = [d for d in decisions if d.spread is not None]
    if not observed:
        return "NO_OBSERVED_SPREAD_LABELS"
    strict = any(d.spread_window_end_s is not None or d.annotation_unit == "contact" for d in observed)
    if not strict:
        return "LEGACY_INTERVAL_UNSPECIFIED"
    for d in observed:
        start, end = d.spread_time_s, d.spread_window_end_s
        expected = np.asarray([d.consensus_ueo_s + cfg.spread[0], d.consensus_ueo_s + cfg.spread[1]])
        if start is None or end is None or not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("SPREAD_TARGET_TIME_MISMATCH: observed spread label lacks a valid recording-relative interval")
        if not np.isfinite(expected).all() or not np.allclose([start, end], expected, rtol=0, atol=1e-9):
            raise ValueError(
                "SPREAD_TARGET_TIME_MISMATCH: expert spread interval "
                f"[{start}, {end}) differs from consensus feature interval {expected.tolist()}; "
                "a documented target/protocol decision is required, not silent realignment"
            )
    return "EXPLICIT_INTERVAL_ALIGNED"


def _group_decisions(decisions: list[ExpertDecision]):
    groups: dict[tuple[str, str], list[ExpertDecision]] = defaultdict(list)
    for d in decisions:
        groups[(d.patient_id, d.seizure_id)].append(d)
    return groups


def _label_fields(values: list[bool | None], prefix: str) -> dict[str, float | int]:
    observed = [bool(x) for x in values if x is not None]
    if not observed:
        return {
            f"{prefix}_votes": 0,
            f"n_{prefix}_annotators": 0,
            f"{prefix}_soft": float("nan"),
            f"{prefix}_majority": 0,
            f"observed_{prefix}_ambiguity": float("nan"),
        }
    votes = sum(int(x) for x in observed)
    derived = derive_vote_labels(votes, len(observed))
    return {
        f"{prefix}_votes": votes,
        f"n_{prefix}_annotators": len(observed),
        f"{prefix}_soft": derived.soft,
        f"{prefix}_majority": int(derived.majority),
        f"observed_{prefix}_ambiguity": derived.entropy_bits,
    }


def _electrode_coordinates(root: Path, patient_id: str) -> dict[str, tuple[float, float, float]]:
    candidates = list(root.glob(f"sub-{patient_id}/**/*electrodes.tsv")) + list(root.glob(f"{patient_id}/**/*electrodes.tsv"))
    if not candidates and patient_id.startswith("sub-"):
        candidates = list(root.glob(f"{patient_id}/**/*electrodes.tsv"))
    if not candidates:
        # Canonical patient IDs may already be full BIDS subject IDs; fall back to suffix search.
        candidates = [p for p in root.rglob("*electrodes.tsv") if patient_id in p.as_posix()]
    if not candidates:
        return {}
    table = pd.read_csv(candidates[0], sep="\t", dtype=str)
    name_column = "name" if "name" in table else "label"
    if not {name_column, "x", "y", "z"}.issubset(table.columns):
        return {}
    out: dict[str, tuple[float, float, float]] = {}
    for row in table.to_dict(orient="records"):
        try:
            out[str(row[name_column])] = (float(row["x"]), float(row["y"]), float(row["z"]))
        except (TypeError, ValueError):
            continue
    return out


def _pair_midpoint(pair: tuple[str, str, str], coords: dict[str, tuple[float, float, float]]) -> tuple[float, float, float] | None:
    _, a, b = pair
    if a not in coords or b not in coords:
        return None
    return tuple((coords[a][i] + coords[b][i]) / 2.0 for i in range(3))  # type: ignore[return-value]


NEURAL_BIDS_CHANNEL_TYPES = {"SEEG"}


def _normalized_name(name: str) -> str:
    """Comparison key only; source signal and channel labels remain untouched."""
    return re.sub(r"\s*-\s*", "-", " ".join(str(name).strip().split())).casefold()


def _usable_channel_indices(root: Path, rel_recording: str, raw) -> tuple[list[int], list[dict[str, str]]]:
    """Require explicit SEEG typing and record every excluded input channel."""
    names = list(raw.ch_names)
    normalized = [_normalized_name(name) for name in names]
    if len(normalized) != len(set(normalized)):
        raise ValueError("duplicate channel names after conservative normalization")
    excluded = set(raw.info.get("bads", []))
    reasons: dict[str, str] = {name: "RAW_BAD" for name in excluded}
    recording = root / rel_recording
    stem = recording.stem
    sidecar_name = (stem[:-5] if stem.endswith("_ieeg") else stem) + "_channels.tsv"
    sidecar = recording.with_name(sidecar_name)
    if sidecar.exists():
        table = pd.read_csv(sidecar, sep="\t", dtype=str).fillna("")
        if not {"name", "type"}.issubset(table.columns):
            raise ValueError("channels sidecar requires name and type columns")
        lookup = {_normalized_name(str(row["name"])): row for row in table.to_dict(orient="records")}
        if len(lookup) != len(table):
            raise ValueError("duplicate channels.tsv names after normalization")
        for name in names:
            row = lookup.get(_normalized_name(name))
            if row is None:
                reasons[name] = "MISSING_CHANNEL_SIDECAR_ROW"
            elif str(row.get("type", "")).strip().upper() not in NEURAL_BIDS_CHANNEL_TYPES:
                reasons[name] = "NON_SEEG_OR_UNKNOWN_TYPE"
            elif str(row.get("status", "good")).strip().lower() == "bad":
                reasons[name] = "BIDS_BAD"
    else:
        raise ValueError("channels sidecar required to verify SEEG channel type")
    return [i for i, name in enumerate(names) if name not in reasons], [
        {"channel_name": name, "reason": reasons[name]} for name in names if name in reasons
    ]


def _verified_pairs(root: Path, rel_recording: str, names: list[str]) -> list[tuple[str, str, str]]:
    """Cross-check numeric shaft adjacency against the electrode inventory."""
    rec = root / rel_recording
    subjects = [root / part for part in rec.relative_to(root).parent.parts if part.startswith("sub-")]
    candidates = sorted(rec.parent.glob("*_electrodes.tsv"))
    if not candidates and len(subjects) == 1:
        candidates = sorted(subjects[0].glob("derivatives/electrodes.tsv"))
    if len(candidates) != 1:
        raise ValueError("electrode inventory is missing or ambiguous for bipolar derivation")
    table = pd.read_csv(candidates[0], sep="\t", dtype=str).fillna("")
    name_column = "name" if "name" in table else "label"
    if name_column not in table:
        raise ValueError("electrodes.tsv has no contact names")
    known = {_normalized_name(x) for x in table[name_column].astype(str)}
    if len(known) != len(table):
        raise ValueError("duplicate electrode inventory names")
    pairs = longitudinal_bipolar_pairs(names)
    valid = [p for p in pairs if _normalized_name(p[1]) in known and _normalized_name(p[2]) in known]
    if not valid and pairs:
        raise ValueError("all inferred bipolar pairs have a contact missing from electrodes.tsv")
    return valid


def extract_bids_feature_table(
    root: str | Path,
    *,
    config: ExtractionConfig | None = None,
    lowpass_hz: float | None = None,
    annotation_path: str | Path | None = None,
) -> tuple[pd.DataFrame, ExtractionSummary]:
    """Extract electrode-level onset/spread features from a canonicalized BIDS dataset.

    `lowpass_hz` remains as a backwards-compatible override. The primary configuration is
    immutable at 100 Hz; sensitivity runs should supply an explicit `ExtractionConfig`.
    """
    root = Path(root)
    cfg = config or ExtractionConfig()
    if lowpass_hz is not None:
        cfg = ExtractionConfig(**{**cfg.__dict__, "lowpass_hz": float(lowpass_hz)})
    groups = _group_decisions(load_annotation_contract(root, annotation_path=annotation_path))
    rows: list[dict] = []
    excluded: list[dict[str, str]] = []
    excluded_channels: list[dict[str, str]] = []
    for (patient_id, seizure_id), decisions in sorted(groups.items()):
        seizure_row_start = len(rows)
        try:
            recordings = {d.recording for d in decisions}
            onset_times = {d.consensus_ueo_s for d in decisions}
            if len(recordings) != 1 or len(onset_times) != 1:
                raise ValueError("ambiguous recording or consensus UEO in annotation contract")
            spread_alignment = _validate_spread_alignment(decisions, cfg) if cfg.compute_spread else "OUT_OF_SCOPE"
            rel_recording = next(iter(recordings))
            raw = load_recording(root / rel_recording, preload=True)
            sfreq = float(raw.info["sfreq"])
            channel_names = list(raw.ch_names)
            data = raw.get_data()
            good_indices, channel_reasons = _usable_channel_indices(root, rel_recording, raw)
            excluded_channels.extend({"patient_id": patient_id, "seizure_id": seizure_id, **r} for r in channel_reasons)
            if len(good_indices) < 2:
                raise ValueError("insufficient good neural channels")
            data = data[good_indices]
            good_names = [channel_names[i] for i in good_indices]
            pairs = _verified_pairs(root, rel_recording, good_names)
            verified_names = {pair[0] for pair in pairs}
            excluded_channels.extend(
                {"patient_id": patient_id, "seizure_id": seizure_id, "channel_name": name,
                 "reason": "UNVERIFIED_ELECTRODE_CONTACT"}
                for name, _, _ in longitudinal_bipolar_pairs(good_names) if name not in verified_names
            )
            if not pairs:
                raise ValueError("no valid longitudinal bipolar pairs")
            coords = _electrode_coordinates(root, patient_id)
            name_to_index = {name: i for i, name in enumerate(good_names)}
            index_pairs = [(name_to_index[a], name_to_index[b]) for _, a, b in pairs]
            filtered = _filter_channels(data, sfreq, cfg)
            derived = bipolar_reference(filtered, index_pairs)
            # This extractor requires an independently verified bipolar label namespace.
            # Pennsieve's raw contact selections do not establish that namespace.
            # CAR sensitivity retains the derived-pair universe used by this extractor.
            if cfg.reference == "car":
                derived = common_average_reference(derived)
            ueo_s = next(iter(onset_times))
            event_sample = round(ueo_s * sfreq)
            windows = segment_analysis_windows(
                derived,
                sfreq,
                event_sample,
                baseline=cfg.baseline,
                onset=cfg.onset,
                spread=cfg.spread if cfg.compute_spread else cfg.onset,
                later_ictal=(10.0, 20.0) if cfg.compute_spread else None,
            )
            noisy_pairs = baseline_noise_outliers(windows.baseline, threshold_mad=cfg.artifact_mad)
            # Optional connectivity features are signal-derived only; no held-out labels are used.
            # They are not part of the frozen primary model but are persisted for prespecified
            # signal-vs-connectivity ablations.
            if cfg.compute_connectivity:
                baseline_aec = node_strength(amplitude_envelope_correlation(windows.baseline))
                onset_aec = node_strength(amplitude_envelope_correlation(windows.onset))
                spread_aec = node_strength(amplitude_envelope_correlation(windows.spread)) if cfg.compute_spread else np.full(len(pairs), np.nan)
                baseline_plv = node_strength(phase_locking_value(windows.baseline))
                onset_plv = node_strength(phase_locking_value(windows.onset))
                spread_plv = node_strength(phase_locking_value(windows.spread)) if cfg.compute_spread else np.full(len(pairs), np.nan)
            else:
                baseline_aec = onset_aec = spread_aec = np.full(len(pairs), np.nan)
                baseline_plv = onset_plv = spread_plv = np.full(len(pairs), np.nan)
            annotators = sorted({d.annotator_code for d in decisions})
            spread_times = {d.spread_time_s for d in decisions if d.spread_time_s is not None}
            spread_time_s = next(iter(spread_times)) if len(spread_times) == 1 else float("nan")
            labels_by_channel: dict[str, dict[str, tuple[bool | None, bool | None]]] = defaultdict(dict)
            for d in decisions:
                labels_by_channel[_normalized_name(d.channel_name)][d.annotator_code] = (d.onset, d.spread)
            pair_names = [p[0] for p in pairs]
            pair_keys = [_normalized_name(p) for p in pair_names]
            if len(set(pair_keys)) != len(pair_keys):
                raise ValueError("bipolar names collide after normalization")
            unknown_positive = sorted(
                {
                    d.channel_name
                    for d in decisions
                    if (d.onset is True or (cfg.compute_spread and d.spread is True)) and _normalized_name(d.channel_name) not in pair_keys
                }
            )
            if unknown_positive:
                raise ValueError(
                    f"positive labels do not map to bipolar namespace: {unknown_positive[:5]}"
                )
            for idx, channel_name in enumerate(pair_names):
                if idx in noisy_pairs:
                    excluded_channels.append({"patient_id": patient_id, "seizure_id": seizure_id,
                                              "channel_name": channel_name, "reason": "ABNORMALLY_NOISY_BASELINE"})
                    continue
                per_annotator = labels_by_channel.get(_normalized_name(channel_name), {})
                if not per_annotator:
                    raise ValueError(f"missing annotator decisions for {channel_name}")
                onset_values = [per_annotator[a][0] for a in annotators if a in per_annotator]
                spread_values = [per_annotator[a][1] for a in annotators if a in per_annotator]
                baseline_quality = signal_quality(windows.baseline[idx])
                onset_quality = signal_quality(windows.onset[idx])
                spread_quality = signal_quality(windows.spread[idx]) if cfg.compute_spread else None
                if not baseline_quality.finite or baseline_quality.flatline:
                    excluded_channels.append({"patient_id": patient_id, "seizure_id": seizure_id,
                                              "channel_name": channel_name,
                                              "reason": "NON_FINITE_BASELINE" if not baseline_quality.finite else "FLAT_BASELINE"})
                    continue
                if onset_quality.saturation_fraction > 0.01 or baseline_quality.saturation_fraction > 0.01:
                    excluded_channels.append({"patient_id": patient_id, "seizure_id": seizure_id,
                                              "channel_name": channel_name, "reason": "SATURATED_SIGNAL"})
                    continue
                onset_features = baseline_normalized_contact_features(
                    windows.baseline[idx],
                    windows.onset[idx],
                    sfreq=sfreq,
                    lowpass_hz=cfg.lowpass_hz,
                    artifact_mad=cfg.artifact_mad,
                    min_baseline_windows=cfg.min_baseline_windows,
                    robust_normalization=cfg.robust_normalization,
                )
                spread_features = baseline_normalized_contact_features(
                    windows.baseline[idx],
                    windows.spread[idx],
                    sfreq=sfreq,
                    lowpass_hz=cfg.lowpass_hz,
                    artifact_mad=cfg.artifact_mad,
                    min_baseline_windows=cfg.min_baseline_windows,
                    robust_normalization=cfg.robust_normalization,
                ) if cfg.compute_spread else {}
                if not cfg.enable_high_gamma:
                    for features in ((onset_features, spread_features) if cfg.compute_spread else (onset_features,)):
                        features["high_gamma_power_z"] = float("nan")
                        features["high_gamma_available"] = False
                row = {
                    "connectivity_computed": cfg.compute_connectivity,
                    "patient_id": patient_id,
                    "seizure_id": seizure_id,
                    "seizure_type": decisions[0].seizure_type or "unknown",
                    "electrode_id": channel_name,
                    "anode_contact": pairs[idx][1],
                    "cathode_contact": pairs[idx][2],
                    "sfreq": sfreq,
                    "consensus_ueo_s": ueo_s,
                    "spread_time_s": spread_time_s,
                    "spread_target_alignment": spread_alignment,
                    "spread_feature_start_s": ueo_s + cfg.spread[0] if cfg.compute_spread else float("nan"),
                    "spread_feature_end_s": ueo_s + cfg.spread[1] if cfg.compute_spread else float("nan"),
                    "source_recording": rel_recording,
                    "preprocessing_configuration": cfg.name,
                    "signal_quality_baseline": baseline_quality.score,
                    "signal_quality_onset": onset_quality.score,
                    "signal_quality_spread": spread_quality.score if spread_quality is not None else float("nan"),
                    "onset_aec_node_strength_change": float(onset_aec[idx] - baseline_aec[idx]),
                    "spread_aec_node_strength_change": float(spread_aec[idx] - baseline_aec[idx]),
                    "onset_plv_node_strength_change": float(onset_plv[idx] - baseline_plv[idx]),
                    "spread_plv_node_strength_change": float(spread_plv[idx] - baseline_plv[idx]),
                    **_label_fields(onset_values, "onset"),
                    **_label_fields(spread_values, "spread"),
                    "onset_annotator_labels_json": json.dumps(
                        {a: per_annotator[a][0] for a in annotators if a in per_annotator}, sort_keys=True
                    ),
                    "spread_annotator_labels_json": json.dumps(
                        {a: per_annotator[a][1] for a in annotators if a in per_annotator}, sort_keys=True
                    ),
                }
                midpoint = _pair_midpoint(pairs[idx], coords)
                if midpoint is not None:
                    row.update({"x_mm": midpoint[0], "y_mm": midpoint[1], "z_mm": midpoint[2]})
                else:
                    row.update({"x_mm": float("nan"), "y_mm": float("nan"), "z_mm": float("nan")})
                row.update({f"onset_{k}": v for k, v in onset_features.items()})
                row.update({f"spread_{k}": v for k, v in spread_features.items()})
                rows.append(row)
        except Exception as exc:
            del rows[seizure_row_start:]
            excluded.append({"patient_id": patient_id, "seizure_id": seizure_id, "reason": str(exc)})
    if not rows:
        reasons = "; ".join(x["reason"] for x in excluded[:3])
        raise ValueError(f"no seizures were extractable: {reasons}")
    frame = pd.DataFrame(rows)
    # Geometry features are label-free and computed within each implanted seizure/contact set.
    # Missing coordinates stay explicitly unavailable rather than being imputed anatomically.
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
