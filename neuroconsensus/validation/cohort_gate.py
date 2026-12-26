"""Fail-closed, descriptive cohort inventory before model development.

The primary vote gate requires the canonical per-rater table produced from source
annotations. External single-rater cohorts can be inventoried, but cannot pass
the primary disagreement gate by silently treating missing votes as negatives.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.pipeline.extract_bids import _normalized_name, _verified_pairs
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs

RECORDING_SUFFIXES = {".edf", ".bdf", ".vhdr", ".set"}
REQUIRED = {"patient_id", "seizure_id", "recording", "annotator_code", "channel_name", "onset", "consensus_ueo_s"}


def _missing(value: object) -> bool:
    return str(value).strip().lower() in {"", "nan", "none", "null", "na", "n/a", "."}


def _sidecar(path: Path, suffix: str) -> Path:
    stem = path.stem.removesuffix("_ieeg")
    return path.with_name(f"{stem}_{suffix}.tsv")


def _table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()


def _bin_agreement(votes: pd.DataFrame) -> dict:
    """Observed pairwise binary concordance; avoids interpreting abstentions as votes."""
    agree = total = 0
    for _, group in votes.groupby(["patient_id", "seizure_id", "channel_name"]):
        labels = group.loc[group.onset_observed == "1", "onset"].tolist()
        for i, left in enumerate(labels):
            for right in labels[i + 1:]:
                total += 1
                agree += left == right
    return {"pairwise_agreement": agree / total if total else None, "compared_pairs": total}


def run_cohort_gate(
    root: str | Path, *, annotations_path: str | Path | None = None,
    min_disagreement_patients: int = 5, require_multi_expert: bool = True,
) -> dict:
    """Inventory a local BIDS cohort and refuse unsupported training claims.

    ``min_disagreement_patients`` is an explicit protocol parameter; callers must
    document deviations from the default before inspecting outcomes.
    """
    root = Path(root).resolve()
    failures: list[str] = []
    warnings: list[str] = []
    exclusions: list[dict] = []
    if min_disagreement_patients < 2:
        raise ValueError("at least two independent disagreement patients required")
    recordings = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in RECORDING_SUFFIXES) if root.exists() else []
    if not recordings:
        failures.append("no local recordings; metadata-only or unavailable data cannot pass")
    participants = _table(root / "participants.tsv")
    ids = participants.get("participant_id", pd.Series(dtype=str)).astype(str).str.removeprefix("sub-").tolist()
    if not ids or any(_missing(pid) for pid in ids) or len(set(ids)) != len(ids):
        failures.append("participant identities missing, blank, or duplicated")
    patient_ids = set(ids)
    recording_info: list[dict] = []
    durations: dict[str, float] = {}
    namespaces: dict[str, dict[str, set[str]]] = {}
    for path in recordings:
        relative = path.relative_to(root).as_posix()
        subject_dirs = [part.removeprefix("sub-") for part in path.relative_to(root).parent.parts if part.startswith("sub-")]
        if len(subject_dirs) != 1 or subject_dirs[0] not in patient_ids:
            failures.append(f"recording patient identity ambiguous or missing from participants: {relative}")
        channel_file = _sidecar(path, "channels")
        channels = _table(channel_file)
        names = channels.get("name", pd.Series(dtype=str)).astype(str).tolist()
        missing_names = sum(_missing(name) for name in names)
        duplicates = sorted(name for name, count in Counter(_normalized_name(n) for n in names).items() if count > 1 and not _missing(name))
        types = dict(Counter(channels.get("type", pd.Series(dtype=str)).astype(str).str.upper()))
        if not names or missing_names or duplicates:
            failures.append(f"channel namespace absent, blank, or duplicated: {relative}")
        if not types:
            warnings.append(f"channel types unavailable: {relative}")
        try:
            raw = load_recording(path, preload=False)
            sfreq = float(raw.info["sfreq"])
            if not np.isfinite(sfreq) or sfreq <= 0:
                raise ValueError("invalid sampling rate")
            duration = raw.n_times / sfreq
            durations[relative] = duration
            raw_names = list(raw.ch_names)
            if len(raw_names) != len(names) or set(raw_names) != set(names):
                failures.append(f"raw and sidecar channels disagree: {relative}")
            raw.close()
        except Exception as exc:
            failures.append(f"recording header unreadable: {relative}: {exc}")
            sfreq = duration = None
            raw_names = []
            exclusions.append({"recording": relative, "reason": "unreadable header"})
        electrodes = sorted(path.parent.glob("*_electrodes.tsv"))
        if not electrodes and len(subject_dirs) == 1:
            electrodes = sorted((root / f"sub-{subject_dirs[0]}" / "derivatives").glob("electrodes.tsv"))
        coords = sorted(path.parent.glob("*_coordsystem.json"))
        coordinate_metadata = sorted((root / f"sub-{subject_dirs[0]}" / "derivatives").glob("electrodes.json")) if len(subject_dirs) == 1 else []
        usable = [str(row["name"]) for row in channels.to_dict(orient="records")
                  if str(row.get("type", "")).strip().upper() == "SEEG"
                  and str(row.get("status", "good")).strip().lower() != "bad"]
        namespaces[relative] = {
            "contact": {_normalized_name(name) for name in usable},
            "bipolar": {_normalized_name(pair[0]) for pair in longitudinal_bipolar_pairs(usable)},
        }
        verified: list[tuple[str, str, str]] = []
        try:
            verified = _verified_pairs(root, relative, usable)
            verified_names = {pair[0] for pair in verified}
            exclusions.extend({"recording": relative, "channel_name": pair[0],
                               "reason": "UNVERIFIED_ELECTRODE_CONTACT"}
                              for pair in longitudinal_bipolar_pairs(usable) if pair[0] not in verified_names)
        except ValueError as exc:
            exclusions.append({"recording": relative, "reason": f"electrode adjacency cannot be verified: {exc}"})
        recording_info.append({"path": relative, "patient_id": subject_dirs[0] if len(subject_dirs) == 1 else None,
                               "duration_s": duration, "sampling_frequency_hz": sfreq,
                               "raw_channel_count": len(raw_names), "sidecar_channel_count": len(names),
                               "good_seeg_contact_count": len(usable),
                               "candidate_bipolar_pair_count": len(longitudinal_bipolar_pairs(usable)),
                               "verified_bipolar_pair_count": len(verified),
                               "missing_channel_names": missing_names, "duplicate_channel_names": duplicates,
                               "electrode_types": types, "electrodes_available": bool(electrodes),
                               "coordinate_system_available": bool(coords),
                               "coordinate_metadata_available": bool(coordinate_metadata)})
    annotation_file = Path(annotations_path) if annotations_path else root / "neuroconsensus_annotations.tsv"
    votes = _table(annotation_file)
    missingness = {}
    prevalence = None
    agreement = {"pairwise_agreement": None, "compared_pairs": 0}
    expert_counts = {}
    annotation_unit = None
    denominator_status = "not assessed"
    disagreement_patients = set()
    seizure_keys: set[tuple[str, str]] = set()
    if votes.empty or not REQUIRED.issubset(votes.columns):
        failures.append(f"canonical individual annotations unavailable or incomplete: {annotation_file}")
    else:
        units = set(votes.annotation_unit) if "annotation_unit" in votes else {"bipolar"}
        if len(units) != 1 or next(iter(units)) not in {"contact", "bipolar"}:
            failures.append("annotation unit is ambiguous or unsupported")
        else:
            annotation_unit = next(iter(units))
        if annotation_unit == "contact":
            # Source reviewers could hide channels. A positive selection is observed, but
            # unselected contacts are not verified negatives without a visibility record.
            verified = set(votes.get("negative_visibility_verified", pd.Series(dtype=str)).astype(str))
            if verified != {"1"}:
                denominator_status = "unknown: source does not report each expert's hidden-channel mask"
                failures.append("expert denominators unknown: unselected source contacts cannot be assumed negative")
            else:
                denominator_status = "verified by explicit source visibility evidence"
        else:
            denominator_status = "explicit bipolar decisions"
        if "onset_observed" not in votes:
            # The frozen canonical contract uses blank onset for an unobserved vote.
            votes["onset_observed"] = votes["onset"].map(lambda value: "0" if _missing(value) else "1")
        missingness = {name: int(sum(_missing(v) for v in votes[name])) for name in votes.columns}
        if any(_missing(v) for field in ("patient_id", "seizure_id", "recording", "annotator_code", "channel_name", "onset_observed") for v in votes[field]):
            failures.append("annotation identity, recording, channel, or observation flag is missing")
        if any(value not in {"0", "1"} for value in votes.onset_observed):
            failures.append("onset observation flags must be 0 or 1")
        if any(value not in {"0", "1"} for value in votes.loc[votes.onset_observed == "1", "onset"]):
            failures.append("observed expert onset labels must be 0 or 1")
        if any(not _missing(value) for value in votes.loc[votes.onset_observed == "0", "onset"]):
            failures.append("unobserved expert decisions cannot carry an onset label")
        if votes.duplicated(["patient_id", "seizure_id", "recording", "annotator_code", "channel_name"]).any():
            failures.append("duplicate patient-seizure-recording-rater-channel decisions")
        seizure_recordings = votes.groupby(["patient_id", "seizure_id"])["recording"].nunique()
        if (seizure_recordings != 1).any():
            failures.append("seizure identity links to multiple recordings; patient split unsafe")
        for (pid, sid), group in votes.groupby(["patient_id", "seizure_id"]):
            seizure_keys.add((pid, sid))
            recordings_for_group = set(group.recording)
            if pid not in patient_ids or any(not name.startswith(f"sub-{pid}/") for name in recordings_for_group):
                failures.append(f"annotation patient does not match BIDS recording: {pid}/{sid}")
            for rec in recordings_for_group:
                if rec not in namespaces or {_normalized_name(x) for x in group.channel_name} != namespaces[rec].get(annotation_unit, set()):
                    failures.append(f"annotation channels cannot be aligned to recording: {pid}/{sid}/{rec}")
                try:
                    times = {float(x) for x in group.consensus_ueo_s}
                    if len(times) != 1 or not all(np.isfinite(t) for t in times):
                        raise ValueError("ambiguous or nonfinite onset")
                    onset = next(iter(times))
                    if rec in durations and not (onset >= 60 and onset + 10 <= durations[rec]):
                        raise ValueError("baseline or onset/spread window outside recording")
                except ValueError as exc:
                    failures.append(f"annotation time cannot be aligned to recording: {pid}/{sid}/{rec}: {exc}")
            raters = set(group.annotator_code)
            expert_counts[f"{pid}/{sid}"] = len(raters)
            for channel, channel_votes in group.groupby("channel_name"):
                if set(channel_votes.annotator_code) != raters:
                    failures.append(f"expert denominator or channel decision missing: {pid}/{sid}/{channel}")
                observed = channel_votes[channel_votes.onset_observed == "1"]
                if observed.empty and not denominator_status.startswith("unknown"):
                    failures.append(f"no observed expert denominator: {pid}/{sid}/{channel}")
                elif observed.onset.nunique() > 1:
                    disagreement_patients.add(pid)
        if annotation_unit == "contact" and denominator_status.startswith("unknown"):
            # Agreement and prevalence require known negatives. Counting only selected
            # positives would misleadingly report 100% prevalence.
            agreement = {"pairwise_agreement": None, "compared_pairs": 0}
            prevalence = None
        else:
            agreement = _bin_agreement(votes)
            observed = votes[votes.onset_observed == "1"]
            prevalence = float((observed.onset == "1").mean()) if len(observed) else None
        if require_multi_expert and any(n < 2 for n in expert_counts.values()):
            failures.append("at least one seizure has fewer than two identified experts")
    if require_multi_expert and len(disagreement_patients) < min_disagreement_patients:
        failures.append(f"only {len(disagreement_patients)} patients with usable disagreement; minimum {min_disagreement_patients}")
    report = {"dataset_root": str(root), "annotation_file": str(annotation_file), "passed": not failures,
              "annotation_unit": annotation_unit, "expert_denominator_status": denominator_status,
              "hard_gate_failures": sorted(set(failures)), "warnings": warnings,
              "participants_found": len(patient_ids), "seizures_found": len(seizure_keys),
              "recordings_found": len(recordings), "recordings": recording_info,
              "total_recording_duration_s": sum(r["duration_s"] or 0 for r in recording_info),
              "sampling_rate_distribution": dict(Counter(str(r["sampling_frequency_hz"]) for r in recording_info)),
              "channel_count_distribution": dict(Counter(str(r["raw_channel_count"]) for r in recording_info)),
              "annotation_counts_per_expert": dict(Counter(votes.annotator_code)) if "annotator_code" in votes else {},
              "positive_onset_selections_per_expert": dict(Counter(votes.loc[votes.onset == "1", "annotator_code"])) if "onset" in votes and "annotator_code" in votes else {},
              "seizures_per_expert": dict(Counter(votes[["annotator_code", "patient_id", "seizure_id"]]
                                                  .drop_duplicates().annotator_code))
              if {"annotator_code", "patient_id", "seizure_id"}.issubset(votes.columns) else {},
              "explicit_onset_positives_per_expert": dict(Counter(votes.loc[votes.onset == "1", "annotator_code"]))
              if {"onset", "annotator_code"}.issubset(votes.columns) else {},
              "experts_per_seizure": expert_counts, "expert_agreement": agreement,
              "onset_vote_prevalence": prevalence, "missing_data_by_field": missingness,
              "disagreement_patient_count": len(disagreement_patients), "exclusions": exclusions}
    return report


def write_cohort_report(report: dict, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
