from __future__ import annotations

import ast
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd

from neuroconsensus.io.mne_loader import load_recording


class Pennsieve530CanonicalizationError(ValueError):
    pass


@dataclass(frozen=True)
class CanonicalizationSummary:
    patients: int
    seizures: int
    decisions: int
    clinicians_min: int
    clinicians_max: int
    source_consensus_mismatches: int
    output_path: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _parse_literal(value: Any, *, field: str) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise Pennsieve530CanonicalizationError(f"{field} is missing")
    text = str(value).strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(text)
        except Exception:
            pass
    raise Pennsieve530CanonicalizationError(f"could not parse {field} as a serialized list")


def _as_list(value: Any, *, field: str) -> list:
    parsed = _parse_literal(value, field=field)
    if not isinstance(parsed, (list, tuple)):
        raise Pennsieve530CanonicalizationError(f"{field} must be a list")
    return list(parsed)


def _channel_set(value: Any, *, field: str) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null", "[]"}:
            return set()
        try:
            parsed = _parse_literal(text, field=field)
        except Pennsieve530CanonicalizationError:
            # A single source contact is valid; arbitrary delimiter splitting is not.
            return {text}
    else:
        parsed = value
    if isinstance(parsed, str):
        return {parsed.strip()}
    if not isinstance(parsed, (list, tuple, set)):
        raise Pennsieve530CanonicalizationError(f"{field} clinician channel selection is not a list/set")
    return {str(x).strip() for x in parsed if str(x).strip()}


def _optional_channel_decision(value: Any, *, field: str) -> set[str] | None:
    """Distinguish a missing clinician decision from an observed empty selection."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str) and value.strip().lower() in {"nan", "none", "null", "na", "n/a", "."}:
        return None
    return _channel_set(value, field=field)


def _optional_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null", "na", "n/a", "."}:
        return None
    return float(value)


def _channels_sidecar(recording: Path) -> Path:
    stem = recording.stem
    base = stem[:-5] if stem.endswith("_ieeg") else stem
    return recording.with_name(base + "_channels.tsv")


def _valid_contact_namespace(recording: Path) -> list[str]:
    sidecar = _channels_sidecar(recording)
    if not sidecar.exists():
        raise Pennsieve530CanonicalizationError(f"channels.tsv missing for {recording}")
    table = pd.read_csv(sidecar, sep="\t", dtype=str).fillna("")
    if "name" not in table:
        raise Pennsieve530CanonicalizationError(f"channels.tsv lacks name column: {sidecar}")
    names: list[str] = []
    all_names: list[str] = []
    for row in table.to_dict(orient="records"):
        name = str(row.get("name", "")).strip()
        if not name:
            raise Pennsieve530CanonicalizationError(f"blank source channel name in {sidecar}")
        all_names.append(name)
        if str(row.get("status", "good")).strip().lower() == "bad":
            continue
        kind = str(row.get("type", "")).strip().upper()
        if kind != "SEEG":
            continue
        names.append(name)
    normalized = [name.casefold() for name in all_names]
    if len(normalized) != len(set(normalized)):
        raise Pennsieve530CanonicalizationError(f"duplicate source channel names in {sidecar}")
    if not names:
        raise Pennsieve530CanonicalizationError(f"no good SEEG contacts for {recording}")
    raw = load_recording(recording, preload=False)
    try:
        if list(raw.ch_names) != all_names:
            raise Pennsieve530CanonicalizationError(
                f"raw recording and channels.tsv channel names/order disagree: {recording}"
            )
    finally:
        raw.close()
    return names


def _find_recording(root: Path, patient: str, ieeg_id: str, approximate_onset: float) -> Path:
    subject = patient.removeprefix("sub-")
    candidates = sorted(root.glob(f"sub-{subject}/**/*.edf"))
    if not candidates:
        raise Pennsieve530CanonicalizationError(f"no EDF recordings found for {patient}")
    token = str(ieeg_id).strip()
    exact = [p for p in candidates if token and token in p.name]
    if len(exact) == 1:
        return exact[0]
    # The source paper documents that BIDS task names concatenate ictal/stim with the integer-
    # truncated approximate onset time. This is a source-defined linkage rule, not a heuristic
    # invented from model outcomes.
    onset_token = str(int(float(approximate_onset)))
    timed = [p for p in candidates if re.search(rf"_task-(?:ictal|stim){re.escape(onset_token)}_", p.name)]
    if len(timed) == 1:
        return timed[0]
    raise Pennsieve530CanonicalizationError(
        f"recording mapping for patient={patient} iEEG_ID={ieeg_id!r} is ambiguous: "
        f"exact={len(exact)} onset-token={len(timed)}"
    )


def _recording_relative_ueo(recording: Path, approximate_onset: float, consensus_ueo: float) -> float:
    """Use the BIDS event anchor to convert implant time to EDF sample time."""
    base = recording.stem.removesuffix("_ieeg")
    events_path = recording.with_name(base + "_events.tsv")
    if not events_path.exists():
        raise Pennsieve530CanonicalizationError(f"event time anchor missing: {events_path}")
    events = pd.read_csv(events_path, sep="\t")
    if len(events) != 1 or "onset" not in events:
        raise Pennsieve530CanonicalizationError(f"expected one BIDS event time anchor: {events_path}")
    event_onset = float(events.iloc[0]["onset"])
    relative = event_onset + consensus_ueo - approximate_onset
    if not all(math.isfinite(x) for x in (approximate_onset, consensus_ueo, event_onset, relative)) or relative < 0:
        raise Pennsieve530CanonicalizationError(f"invalid recording-relative onset: {events_path}")
    return relative


def _majority_channel_set(clinician_sets: list[set[str] | None]) -> set[str]:
    observed = [values for values in clinician_sets if values is not None]
    if not observed:
        raise Pennsieve530CanonicalizationError("cannot reconstruct consensus from zero observed clinician decisions")
    all_channels = set().union(*observed) if observed else set()
    return {channel for channel in all_channels if sum(channel in values for values in observed) > len(observed) / 2}


def _normalize_source_consensus(value: Any, *, field: str) -> set[str]:
    parsed = _parse_literal(value, field=field)
    return _channel_set(parsed, field=field)


def canonicalize_pennsieve530(root: str | Path, output: str | Path | None = None) -> CanonicalizationSummary:
    """Map Pennsieve 530 v1 source annotations into NeuroConsensus' explicit decision contract.

    Source annotations name electrode contacts, not reconstructed bipolar pairs. Explicit positive
    clinician selections are preserved; unselected contacts remain unknown because the source does
    not record which channels an expert hid. Positive labels must map to good SEEG contacts in the
    raw recording. Source consensus labels/timing are independently reconstructed and checked.
    """
    root = Path(root)
    annotations_path = root / "annotations.tsv"
    participants_path = root / "participants.tsv"
    if not annotations_path.exists() or not participants_path.exists():
        raise Pennsieve530CanonicalizationError("Pennsieve 530 requires dataset-level annotations.tsv and participants.tsv")
    annotations = pd.read_csv(annotations_path, sep="\t", dtype=object)
    required = {"patient", "iEEG_ID", "clinician", "ueo_time", "ueo", "sec", "ueo_time_consensus", "ueo_consensus", "sec_consensus"}
    missing = required - set(annotations.columns)
    if missing:
        raise Pennsieve530CanonicalizationError(f"annotations.tsv missing fields documented by source publication: {sorted(missing)}")
    participants = pd.read_csv(participants_path, sep="\t", dtype=str).fillna("")
    participant_ids = set(participants.get("participant_id", pd.Series(dtype=str)).astype(str).str.removeprefix("sub-"))
    rows: list[dict] = []
    mismatch_count = 0
    clinician_counts: list[int] = []
    seen_seizures: set[tuple[str, str]] = set()
    for source_index, source in annotations.iterrows():
        patient = str(source["patient"]).strip().removeprefix("sub-")
        if participant_ids and patient not in participant_ids:
            raise Pennsieve530CanonicalizationError(f"annotation patient {patient} absent from participants.tsv")
        clinicians = [str(x).strip() for x in _as_list(source["clinician"], field="clinician")]
        ueo_times = [_optional_float(x) for x in _as_list(source["ueo_time"], field="ueo_time")]
        onset_lists = _as_list(source["ueo"], field="ueo")
        spread_lists = _as_list(source["sec"], field="sec")
        if not (len(clinicians) == len(ueo_times) == len(onset_lists) == len(spread_lists)):
            raise Pennsieve530CanonicalizationError(f"source row {source_index} has misaligned clinician annotation list lengths")
        if not clinicians:
            raise Pennsieve530CanonicalizationError(f"source row {source_index} has zero clinician identities")
        if len(set(clinicians)) != len(clinicians):
            raise Pennsieve530CanonicalizationError(f"source row {source_index} repeats a clinician identity")
        clinician_counts.append(len(clinicians))
        consensus_ueo = float(source["ueo_time_consensus"])
        observed_ueos = [value for value in ueo_times if value is not None]
        if not observed_ueos:
            raise Pennsieve530CanonicalizationError(f"source row {source_index} has no observed expert UEO")
        if abs(consensus_ueo - float(median(observed_ueos))) > 1e-6:
            mismatch_count += 1
            raise Pennsieve530CanonicalizationError(f"source consensus UEO does not equal reconstructed median at row {source_index}")
        approximate_onset = float(source["approximate_onset"])
        recording = _find_recording(root, patient, str(source["iEEG_ID"]), approximate_onset)
        recording_ueo = _recording_relative_ueo(recording, approximate_onset, consensus_ueo)
        namespace = _valid_contact_namespace(recording)
        namespace_set = set(namespace)
        onset_sets = [_optional_channel_decision(x, field="ueo") for x in onset_lists]
        spread_sets = [_optional_channel_decision(x, field="sec") for x in spread_lists]
        observed_sets = [values for values in [*onset_sets, *spread_sets] if values is not None]
        unknown_positive = (set().union(*observed_sets) if observed_sets else set()) - namespace_set
        if unknown_positive:
            raise Pennsieve530CanonicalizationError(
                f"source row {source_index} positive channels do not map to good SEEG raw contacts: {sorted(unknown_positive)[:10]}"
            )
        source_onset_consensus = _normalize_source_consensus(source["ueo_consensus"], field="ueo_consensus")
        source_spread_consensus = _normalize_source_consensus(source["sec_consensus"], field="sec_consensus")
        reconstructed_onset = _majority_channel_set(onset_sets)
        reconstructed_spread = _majority_channel_set(spread_sets)
        if reconstructed_onset != source_onset_consensus or reconstructed_spread != source_spread_consensus:
            mismatch_count += 1
            raise Pennsieve530CanonicalizationError(
                f"source consensus channel reconstruction mismatch at row {source_index}: "
                f"onset_symdiff={sorted(reconstructed_onset ^ source_onset_consensus)[:10]}, "
                f"spread_symdiff={sorted(reconstructed_spread ^ source_spread_consensus)[:10]}"
            )
        task = "stimulation" if "task-stim" in recording.name else "spontaneous" if "task-ictal" in recording.name else "unknown"
        # iEEG_ID is a source recording identifier and repeats across distinct seizures.
        # The matched BIDS recording has the event onset and run in its unique stem.
        seizure_id = recording.stem.removesuffix("_ieeg")
        key = (patient, seizure_id)
        if key in seen_seizures:
            raise Pennsieve530CanonicalizationError(f"duplicate seizure identity {key}")
        seen_seizures.add(key)
        rel_recording = recording.relative_to(root).as_posix()
        validation_cohort = "adult_primary_validation" if patient.upper().startswith("HUP") else "pediatric_supplemental" if patient.upper().startswith("CHOP") else "unresolved"
        if validation_cohort == "unresolved":
            raise Pennsieve530CanonicalizationError(f"patient center cannot be resolved from documented HUP/CHOP subject namespace: {patient}")
        for clinician_idx, clinician in enumerate(clinicians):
            source_individual_ueo = ueo_times[clinician_idx]
            # All canonical *_s times use the recording axis. Preserve the
            # implant-relative source time separately; spread is expert-relative.
            individual_ueo = (
                None if source_individual_ueo is None
                else recording_ueo + source_individual_ueo - consensus_ueo
            )
            for channel in namespace:
                rows.append({
                    "patient_id": patient,
                    "seizure_id": seizure_id,
                    "recording": rel_recording,
                    "annotator_code": clinician,
                    "consensus_ueo_s": recording_ueo,
                    "source_consensus_ueo_s_since_implant": consensus_ueo,
                    "individual_ueo_s": "" if individual_ueo is None else individual_ueo,
                    "source_individual_ueo_s_since_implant": "" if source_individual_ueo is None else source_individual_ueo,
                    "spread_time_s": "" if individual_ueo is None else individual_ueo + 10.0,
                    "spread_window_end_s": "" if individual_ueo is None else individual_ueo + 11.0,
                    "channel_name": channel,
                    "onset": 1 if onset_sets[clinician_idx] is not None and channel in onset_sets[clinician_idx] else "",
                    "spread": 1 if spread_sets[clinician_idx] is not None and channel in spread_sets[clinician_idx] else "",
                    "onset_observed": int(onset_sets[clinician_idx] is not None and channel in onset_sets[clinician_idx]),
                    "spread_observed": int(spread_sets[clinician_idx] is not None and channel in spread_sets[clinician_idx]),
                    "ueo_observed": int(ueo_times[clinician_idx] is not None),
                    "annotation_unit": "contact",
                    "negative_visibility_verified": 0,
                    "seizure_type": task,
                    "validation_cohort": validation_cohort,
                    "source_row_provenance": f"annotations.tsv:{int(source_index) + 2}",
                    "source_iEEG_ID": str(source["iEEG_ID"]),
                })
    out = Path(output) if output else root / "neuroconsensus_annotations.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient_id", "seizure_id", "recording", "annotator_code", "consensus_ueo_s",
        "source_consensus_ueo_s_since_implant", "individual_ueo_s", "source_individual_ueo_s_since_implant",
        "spread_time_s", "spread_window_end_s", "channel_name", "onset", "spread", "onset_observed", "spread_observed", "ueo_observed",
        "annotation_unit", "negative_visibility_verified",
        "seizure_type", "validation_cohort", "source_row_provenance", "source_iEEG_ID",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return CanonicalizationSummary(
        patients=len({r["patient_id"] for r in rows}),
        seizures=len(seen_seizures),
        decisions=len(rows),
        clinicians_min=min(clinician_counts) if clinician_counts else 0,
        clinicians_max=max(clinician_counts) if clinician_counts else 0,
        source_consensus_mismatches=mismatch_count,
        output_path=str(out),
    )
