from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_DEFAULT_SOZ_COLUMNS = (
    "soz_channels", "soz", "seizure_onset_zone", "seizure_onset_channels", "onset_channels",
)
_MISSING = {"", "n/a", "na", "none", "unknown", "nan"}
_SOZ_DESCRIPTION_PATTERNS = (
    re.compile(r"(?<![a-z0-9])soz(?![a-z0-9])", re.IGNORECASE),
    re.compile(r"\bseizure[\s_-]*onset[\s_-]*zone\b", re.IGNORECASE),
    re.compile(r"\bearly[\s_-]*onset\b", re.IGNORECASE),
    re.compile(r"\bictal[\s_-]*onset\b", re.IGNORECASE),
)


class ClinicalLabelMappingError(ValueError):
    pass


@dataclass(frozen=True)
class ClinicalLabelMappingSummary:
    source_column: str
    patients_with_labels: int
    patients_without_labels: int
    bipolar_rows: int
    positive_bipolar_rows: int
    bipolar_mapping_rule: str
    unmatched_positive_contacts: tuple[str, ...]
    recordings_with_explicit_labels: int = 0
    recordings_without_explicit_labels: int = 0
    excluded_patients: tuple[str, ...] = ()


def _split_contacts(value: str) -> set[str]:
    value = str(value or "").strip()
    if value.lower() in _MISSING:
        return set()
    value = value.strip("[](){}")
    tokens = re.split(r"[,;|\s]+", value.replace("'", "").replace('"', ""))
    return {token.strip() for token in tokens if token.strip() and token.strip().lower() not in _MISSING}


def _description_is_soz(value: object) -> bool:
    text = str(value or "").strip()
    if text.lower() in _MISSING:
        return False
    # Surgical/resection labels are not SOZ labels and must not be silently substituted.
    if re.search(r"\b(?:resect|resection|ablated|ablation|surgical)\b", text, flags=re.IGNORECASE):
        return False
    return any(pattern.search(text) for pattern in _SOZ_DESCRIPTION_PATTERNS)


def _channels_sidecar_for_recording(root: Path, source_recording: str) -> Path:
    recording = root / source_recording
    name = recording.name
    marker = "_ieeg"
    if marker not in name:
        raise ClinicalLabelMappingError(f"source recording is not a BIDS iEEG filename: {source_recording}")
    prefix = name.split(marker, 1)[0]
    return recording.with_name(f"{prefix}_channels.tsv")


def _explicit_soz_from_channels(path: Path) -> tuple[set[str], str] | None:
    if not path.exists():
        return None
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if "name" not in table.columns:
        raise ClinicalLabelMappingError(f"{path} lacks required channel name column")
    candidate_columns = [
        c for c in ("status_description", "description", "clinical_description", "soz") if c in table.columns
    ]
    if not candidate_columns:
        return None
    positives: set[str] = set()
    observed_nonmissing = False
    used_columns: list[str] = []
    for column in candidate_columns:
        values = table[column].astype(str)
        if any(v.strip().lower() not in _MISSING for v in values):
            observed_nonmissing = True
        column_positive = table.loc[values.map(_description_is_soz), "name"].astype(str).str.strip()
        if len(column_positive):
            positives.update(x for x in column_positive if x)
            used_columns.append(column)
    # A descriptive column that exists but has no explicit SOZ positives is not evidence that every
    # channel is a true negative.  It may simply encode other concepts (e.g. bad-channel reason).
    if not positives:
        return None
    return positives, "channels.tsv:" + "+".join(sorted(set(used_columns)))


def load_patient_soz_contacts(
    bids_root: str | Path,
    *,
    soz_column: str | None = None,
) -> tuple[dict[str, set[str]], str]:
    """Fallback loader for datasets that explicitly place patient-level SOZ contacts in participants.tsv.

    This is *not* the preferred path for the pinned OpenNeuro cohorts; ds004100, for example, places
    explicit SOZ contact labels in recording-level ``channels.tsv`` sidecars.  The fallback is kept
    for a future/source-specific cohort only when the column is explicit and unambiguous.
    """
    root = Path(bids_root)
    participants = root / "participants.tsv"
    if not participants.exists():
        raise ClinicalLabelMappingError("participants.tsv is unavailable for patient-level clinical SOZ fallback")
    table = pd.read_csv(participants, sep="\t", dtype=str).fillna("")
    if "participant_id" not in table:
        raise ClinicalLabelMappingError("participants.tsv lacks participant_id")
    if soz_column is None:
        exact = [c for c in _DEFAULT_SOZ_COLUMNS if c in table.columns]
        if len(exact) != 1:
            fuzzy = [c for c in table.columns if "soz" in c.lower() and "outcome" not in c.lower()]
            if len(fuzzy) == 1:
                exact = fuzzy
        if len(exact) != 1:
            raise ClinicalLabelMappingError(
                "clinical SOZ column is ambiguous/unavailable in participants.tsv; recording-level channels.tsv "
                "labels should be used when present. "
                f"candidate columns={exact or [c for c in table.columns if 'soz' in c.lower() or 'onset' in c.lower()]}"
            )
        soz_column = exact[0]
    if soz_column not in table:
        raise ClinicalLabelMappingError(f"requested clinical SOZ column {soz_column!r} is absent")
    mapping: dict[str, set[str]] = {}
    for row in table.to_dict(orient="records"):
        pid = str(row["participant_id"]).strip()
        contacts = _split_contacts(str(row.get(soz_column, "")))
        if pid and contacts:
            mapping[pid] = contacts
    if not mapping:
        raise ClinicalLabelMappingError("participants.tsv contains no explicit positive SOZ contact sets")
    return mapping, f"participants.tsv:{soz_column}"


def attach_patient_soz_labels(
    frame: pd.DataFrame,
    bids_root: str | Path,
    *,
    soz_column: str | None = None,
    bipolar_rule: str = "either_contact",
) -> tuple[pd.DataFrame, ClinicalLabelMappingSummary]:
    """Attach source-explicit clinical SOZ labels to bipolar feature rows.

    Preferred mapping is recording-level BIDS ``channels.tsv``.  A row is usable only when its source
    recording has at least one *explicit positive* SOZ contact, avoiding the invalid assumption that
    an absent SOZ annotation means every channel is negative.  If no recording-level SOZ labels are
    available anywhere, an explicit patient-level participants.tsv column may be used as a fallback.

    Clinical SOZ consensus is never represented as independent expert votes.  A bipolar derivation is
    positive when either constituent source contact is explicitly SOZ; this approximation is recorded
    as ``APPROXIMATE_SOZ_COMPATIBLE`` provenance.
    """
    if bipolar_rule != "either_contact":
        raise ClinicalLabelMappingError("only the frozen approximate rule 'either_contact' is implemented")
    required = {"patient_id", "electrode_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ClinicalLabelMappingError(f"feature frame lacks {sorted(missing)}")
    if not {"anode_contact", "cathode_contact"}.issubset(frame.columns):
        raise ClinicalLabelMappingError(
            "feature frame must preserve anode_contact and cathode_contact; parsing constituents from a "
            "hyphenated display name is unsafe for source names such as 'EEG LG 01-Ref'"
        )

    root = Path(bids_root)
    out = frame.copy()
    recording_labels: dict[str, set[str]] = {}
    recording_sources: dict[str, str] = {}
    recordings_without: set[str] = set()
    if "source_recording" in out.columns:
        for source_recording in sorted(set(out["source_recording"].astype(str))):
            sidecar = _channels_sidecar_for_recording(root, source_recording)
            explicit = _explicit_soz_from_channels(sidecar)
            if explicit is None:
                recordings_without.add(source_recording)
            else:
                contacts, source = explicit
                recording_labels[source_recording] = contacts
                recording_sources[source_recording] = source

    patient_fallback: dict[str, set[str]] = {}
    fallback_source = ""
    if not recording_labels:
        patient_fallback, fallback_source = load_patient_soz_contacts(root, soz_column=soz_column)

    labels: list[int] = []
    source_values: list[str] = []
    excluded_patients: set[str] = set()
    positive_source_contacts: set[str] = set()
    matched_positive_contacts: set[str] = set()
    for row in out.to_dict(orient="records"):
        pid = str(row["patient_id"])
        source_recording = str(row.get("source_recording") or "")
        if source_recording and source_recording in recording_labels:
            contacts = recording_labels[source_recording]
            source_value = recording_sources[source_recording]
        elif patient_fallback and pid in patient_fallback:
            contacts = patient_fallback[pid]
            source_value = fallback_source
        else:
            labels.append(-1)
            source_values.append("NOT_AVAILABLE")
            excluded_patients.add(pid)
            continue
        anode = str(row["anode_contact"])
        cathode = str(row["cathode_contact"])
        for contact in contacts:
            positive_source_contacts.add(f"{pid}:{contact}")
        positive = anode in contacts or cathode in contacts
        if anode in contacts:
            matched_positive_contacts.add(f"{pid}:{anode}")
        if cathode in contacts:
            matched_positive_contacts.add(f"{pid}:{cathode}")
        labels.append(int(positive))
        source_values.append(source_value)

    out["clinical_soz_label"] = labels
    out["clinical_soz_source"] = source_values
    out["clinical_soz_scope"] = "source-explicit clinical consensus; not independent multi-rater supervision"
    out["clinical_soz_bipolar_mapping"] = "positive if either preserved constituent contact is source-labeled SOZ"
    out = out[out["clinical_soz_label"] >= 0].copy()

    unmatched = tuple(sorted(positive_source_contacts - matched_positive_contacts))
    patients_with = int(out["patient_id"].nunique()) if len(out) else 0
    all_patients = set(frame["patient_id"].astype(str))
    patients_without = len(all_patients - set(out["patient_id"].astype(str))) if len(out) else len(all_patients)
    summary = ClinicalLabelMappingSummary(
        source_column=("recording-level channels.tsv" if recording_labels else fallback_source),
        patients_with_labels=patients_with,
        patients_without_labels=patients_without,
        bipolar_rows=len(out),
        positive_bipolar_rows=int((out["clinical_soz_label"] == 1).sum()) if len(out) else 0,
        bipolar_mapping_rule="either_contact; APPROXIMATE_SOZ_COMPATIBLE, never multi-rater",
        unmatched_positive_contacts=unmatched,
        recordings_with_explicit_labels=len(recording_labels),
        recordings_without_explicit_labels=len(recordings_without),
        excluded_patients=tuple(sorted(excluded_patients)),
    )
    if len(out) == 0 or summary.positive_bipolar_rows == 0:
        raise ClinicalLabelMappingError(
            "clinical SOZ mapping produced no usable positive bipolar rows; source annotation location/channel "
            "namespace must be investigated rather than treating missing annotations as negatives"
        )
    return out, summary


def write_clinical_mapping_summary(summary: ClinicalLabelMappingSummary, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary.__dict__, indent=2, sort_keys=True), encoding="utf-8")
