# Modified for the GPL-3.0-only source distribution. See NOTICE.
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum

from neuroconsensus.data_sources.manifests import DatasetManifest



# Public edition. Subject crosswalks stay outside this repository.
def _documented_aliases(dataset_key: str, patient_id: str) -> tuple[str, ...]:
    if dataset_key in ("openneuro-ds003029", "openneuro-ds003876"):
        raise ValueError("Subject overlap crosswalk not distributed. Review overlap locally before use.")
    return ()

class OverlapStatus(StrEnum):
    NO_EVIDENCE_OF_OVERLAP = "NO_EVIDENCE_OF_OVERLAP"
    KNOWN_OVERLAP = "KNOWN_OVERLAP"
    POSSIBLE_OVERLAP = "POSSIBLE_OVERLAP"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class PatientIdentityEvidence:
    dataset_key: str
    patient_id: str
    institution: str | None = None
    acquisition_date_bucket: str | None = None
    source_publication: str | None = None
    known_aliases: tuple[str, ...] = ()
    recording_fingerprints: tuple[str, ...] = ()
    channel_metadata_fingerprint: str | None = None
    coordinate_fingerprint: str | None = None
    waveform_fingerprints: tuple[str, ...] = ()


def stable_metadata_fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def compare_identity(a: PatientIdentityEvidence, b: PatientIdentityEvidence) -> dict:
    exact_recording = sorted(set(a.recording_fingerprints) & set(b.recording_fingerprints))
    exact_waveform = sorted(set(a.waveform_fingerprints) & set(b.waveform_fingerprints))
    alias_overlap = sorted(set(a.known_aliases) & set(b.known_aliases))
    same_channel_fp = bool(a.channel_metadata_fingerprint and a.channel_metadata_fingerprint == b.channel_metadata_fingerprint)
    same_coordinate_fp = bool(a.coordinate_fingerprint and a.coordinate_fingerprint == b.coordinate_fingerprint)
    same_institution = bool(a.institution and a.institution == b.institution)
    if exact_recording or exact_waveform or alias_overlap:
        status = OverlapStatus.KNOWN_OVERLAP
    elif same_channel_fp and same_coordinate_fp and same_institution:
        status = OverlapStatus.POSSIBLE_OVERLAP
    elif any([same_channel_fp, same_coordinate_fp, same_institution]):
        status = OverlapStatus.UNRESOLVED
    elif a.institution and b.institution and a.institution != b.institution:
        # Distinct verified institutions are affirmative non-overlap evidence at the patient-pair
        # level. Missing institution/identity metadata is not equivalent to evidence of absence.
        status = OverlapStatus.NO_EVIDENCE_OF_OVERLAP
    else:
        status = OverlapStatus.UNRESOLVED
    return {
        "status": status.value,
        "exact_recording_fingerprints": exact_recording,
        "exact_waveform_fingerprints": exact_waveform,
        "known_alias_overlap": alias_overlap,
        "same_channel_metadata_fingerprint": same_channel_fp,
        "same_coordinate_fingerprint": same_coordinate_fp,
        "same_institution": same_institution,
    }


def compare_manifests(a: DatasetManifest, b: DatasetManifest) -> dict:
    by_hash_a = {f.sha256: f.relative_path for f in a.files}
    by_hash_b = {f.sha256: f.relative_path for f in b.files}
    shared = sorted(set(by_hash_a) & set(by_hash_b))
    # Identical generic metadata files are not enough to prove patient overlap, but waveform-sized
    # identical objects are strong evidence worth escalating.
    substantial = [h for h in shared if next(f.bytes for f in a.files if f.sha256 == h) >= 1024 * 1024]
    # Manifest comparison can prove exact overlap but cannot rule out patient overlap when
    # different exports/derivatives contain the same person. Absence of identical hashes is
    # therefore UNRESOLVED until patient-level identity evidence is also evaluated.
    status = OverlapStatus.KNOWN_OVERLAP if substantial else OverlapStatus.UNRESOLVED
    return {
        "status": status.value,
        "shared_file_hashes": shared,
        "shared_substantial_file_hashes": substantial,
        "shared_file_count": len(shared),
        "manifest_only_cannot_rule_out_patient_overlap": True,
    }


def _read_tsv_rows(path):
    import csv
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _institution_from_participant(dataset_key: str, patient_id: str, participant_row: dict[str, str] | None) -> str | None:
    # Dataset 530's HUP/CHOP deidentified subject namespace is documented by its source paper.
    upper = patient_id.upper().removeprefix("SUB-")
    if dataset_key == "pennsieve-530":
        if upper.startswith("HUP"):
            return "HUP"
        if upper.startswith("CHOP"):
            return "CHOP"
    if dataset_key == "openneuro-ds004100":
        # ds004100 is the Hospital of the University of Pennsylvania iEEG cohort.
        return "HUP"
    row = participant_row or {}
    for key in ("institution", "center", "centre", "site", "hospital", "study_site", "center_id", "site_id"):
        value = str(row.get(key, "") or "").strip()
        if value and value.lower() not in {"n/a", "na", "none", "unknown"}:
            return value
    return None


def identity_registry_from_bids(root, *, dataset_key: str, source_publication: str | None = None) -> list[PatientIdentityEvidence]:
    """Build a deidentified patient-identity registry from source metadata only.

    Generic BIDS participant IDs are deliberately *not* treated as aliases because labels such as
    ``sub-01`` routinely recur across unrelated datasets. Fingerprints are metadata fingerprints,
    not claims that two similar implant configurations identify the same patient.
    """
    from pathlib import Path

    root = Path(root)
    participants = _read_tsv_rows(root / "participants.tsv")
    participant_lookup: dict[str, dict[str, str]] = {}
    for row in participants:
        pid = str(row.get("participant_id", "") or "").strip().removeprefix("sub-")
        if pid:
            participant_lookup[pid] = row
    patient_ids = sorted({p.name.removeprefix("sub-") for p in root.glob("sub-*") if p.is_dir()} | set(participant_lookup))
    out: list[PatientIdentityEvidence] = []
    for pid in patient_ids:
        patient_root = root / f"sub-{pid}"
        ch_rows: list[dict[str, str]] = []
        for p in sorted(patient_root.rglob("*_channels.tsv")):
            for row in _read_tsv_rows(p):
                ch_rows.append({
                    "name": str(row.get("name", "") or ""),
                    "type": str(row.get("type", "") or ""),
                    "status": str(row.get("status", "") or ""),
                    "sampling_frequency": str(row.get("sampling_frequency", "") or ""),
                })
        electrode_rows: list[dict[str, str]] = []
        for p in sorted(patient_root.rglob("*_electrodes.tsv")):
            for row in _read_tsv_rows(p):
                electrode_rows.append({k: str(row.get(k, "") or "") for k in ("name", "x", "y", "z")})
        aliases: list[str] = list(_documented_aliases(dataset_key, pid))
        row = participant_lookup.get(pid, {})
        for key in ("original_id", "source_subject_id", "original_subject_id", "source_id"):
            value = str(row.get(key, "") or "").strip()
            if value and value.lower() not in {"n/a", "na", "none", "unknown"}:
                aliases.append(value)
        out.append(PatientIdentityEvidence(
            dataset_key=dataset_key,
            patient_id=pid,
            institution=_institution_from_participant(dataset_key, pid, row),
            source_publication=source_publication,
            known_aliases=tuple(sorted(set(aliases))),
            channel_metadata_fingerprint=stable_metadata_fingerprint(sorted(ch_rows, key=lambda x: json.dumps(x, sort_keys=True))) if ch_rows else None,
            coordinate_fingerprint=stable_metadata_fingerprint(sorted(electrode_rows, key=lambda x: json.dumps(x, sort_keys=True))) if electrode_rows else None,
        ))
    return out


def assess_dataset_overlap(
    source: list[PatientIdentityEvidence],
    target: list[PatientIdentityEvidence],
) -> dict:
    if not source or not target:
        return {
            "status": OverlapStatus.UNRESOLVED.value,
            "reason": "patient identity registry is empty for one or both datasets",
            "source_patients": len(source),
            "target_patients": len(target),
            "pair_counts": {},
            "flagged_pairs": [],
        }
    pair_counts = {status.value: 0 for status in OverlapStatus}
    flagged: list[dict] = []
    worst = OverlapStatus.NO_EVIDENCE_OF_OVERLAP
    precedence = {
        OverlapStatus.NO_EVIDENCE_OF_OVERLAP: 0,
        OverlapStatus.UNRESOLVED: 1,
        OverlapStatus.POSSIBLE_OVERLAP: 2,
        OverlapStatus.KNOWN_OVERLAP: 3,
    }
    for a in source:
        for b in target:
            comparison = compare_identity(a, b)
            status = OverlapStatus(comparison["status"])
            pair_counts[status.value] += 1
            if precedence[status] > precedence[worst]:
                worst = status
            if status != OverlapStatus.NO_EVIDENCE_OF_OVERLAP:
                flagged.append({
                    "source_patient": a.patient_id,
                    "target_patient": b.patient_id,
                    "source_institution": a.institution,
                    "target_institution": b.institution,
                    **comparison,
                })
    return {
        "status": worst.value,
        "source_patients": len(source),
        "target_patients": len(target),
        "pair_counts": pair_counts,
        "flagged_pairs": flagged[:500],
        "truncated_flagged_pairs": max(0, len(flagged) - 500),
        "interpretation": "NO_EVIDENCE_OF_OVERLAP is only emitted when every compared patient pair has affirmative non-overlap evidence under the available deidentified registry. Unknown identity metadata remains UNRESOLVED.",
    }
