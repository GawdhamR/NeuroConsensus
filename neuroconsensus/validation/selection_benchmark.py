"""Independent gate for exploratory first-contact recorded-selection labels."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from neuroconsensus.data_sources.importers.pennsieve530 import (
    _as_list,
    _optional_channel_decision,
    _optional_float,
)
from neuroconsensus.data_sources.manifests import read_manifest, require_verified_manifest
from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.pipeline.extract_bids import (
    _normalized_name,
    _usable_channel_indices,
    _verified_pairs,
)

FIELDS = {"patient_id", "seizure_id", "recording", "annotator_code", "channel_name", "onset", "onset_observed", "ueo_observed", "individual_ueo_s", "consensus_ueo_s", "annotation_unit", "negative_visibility_verified", "source_row_provenance", "seizure_type", "validation_cohort"}


def _verify_source_integrity(root: Path) -> dict:
    acquisition = root.parents[2]
    if root != acquisition / "source/files/DATA":
        raise ValueError("raw DATA path must come from an acquired source/files/DATA tree")
    manifest_path = acquisition / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("pinned acquired-source manifest unavailable")
    manifest = read_manifest(manifest_path)
    if manifest.source_identifier != "pennsieve-530" or manifest.source_version != "1":
        raise ValueError("source manifest does not identify frozen Pennsieve 530 v1")
    result = require_verified_manifest(acquisition / "source", manifest)
    if result.get("passed") is not True:
        raise ValueError("full acquired-source manifest checksum verification failed")
    return {"manifest_path": str(manifest_path), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "dataset_fingerprint": manifest.fingerprint(), "verification": result}


def prepare_selection_benchmark(root: str | Path, source: str | Path, *, min_disagreement_patients: int = 5) -> tuple[pd.DataFrame, dict]:
    root, source = Path(root).resolve(), Path(source).resolve()
    if min_disagreement_patients < 5:
        raise ValueError("prespecified minimum is five disagreement patients")
    source_integrity = _verify_source_integrity(root)
    participants_file, annotations_file = root / "participants.tsv", root / "annotations.tsv"
    for path in (participants_file, annotations_file, source):
        if not path.is_file():
            raise FileNotFoundError(f"required raw/canonical evidence unavailable: {path}")
    participants = pd.read_csv(participants_file, sep="\t", dtype=str, keep_default_na=False)
    raw_annotations = pd.read_csv(annotations_file, sep="\t", dtype=str, keep_default_na=False)
    canonical = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    if not FIELDS.issubset(canonical) or canonical.empty or "participant_id" not in participants:
        raise ValueError("canonical table or participants.tsv lacks required columns")
    if not {"clinician", "ueo", "ueo_time"}.issubset(raw_annotations):
        raise ValueError("raw annotations lack clinician/ueo/ueo_time lists")
    ids = participants.participant_id.str.removeprefix("sub-").tolist()
    if len(ids) != len(set(ids)) or not ids or any(not x for x in ids):
        raise ValueError("participant identity ambiguous")
    if set(canonical.annotation_unit) != {"contact"} or set(canonical.negative_visibility_verified) != {"0"}:
        raise ValueError("canonical source must preserve contact selections and unknown clinical negatives")
    if canonical.duplicated(["patient_id", "seizure_id", "annotator_code", "channel_name"]).any():
        raise ValueError("duplicate canonical decision identity")
    failures, exclusions, output = [], [], []
    for (pid, seizure), group in canonical.groupby(["patient_id", "seizure_id"], sort=True):
        rels = set(group.recording)
        rel = next(iter(rels))
        record = (root / rel).resolve()
        if len(rels) != 1 or pid not in ids or not rel.startswith(f"sub-{pid}/") or not record.is_relative_to(root) or not record.is_file():
            failures.append(f"{pid}/{seizure}: ambiguous patient, seizure, or recording")
            continue
        provenance = set(group.source_row_provenance)
        try:
            if len(provenance) != 1:
                raise ValueError("ambiguous source annotation row")
            prefix, line = next(iter(provenance)).rsplit(":", 1)
            index = int(line) - 2
            if prefix != "annotations.tsv" or index < 0 or index >= len(raw_annotations):
                raise ValueError("invalid source-row provenance")
            original = raw_annotations.iloc[index]
            if str(original.get("patient", "")).removeprefix("sub-") != pid:
                raise ValueError("source-row patient mismatch")
            clinicians = [str(x).strip() for x in _as_list(original.clinician, field="clinician")]
            selections = _as_list(original.ueo, field="ueo")
            times = _as_list(original.ueo_time, field="ueo_time")
            if len(clinicians) < 2 or len(set(clinicians)) != len(clinicians) or len(clinicians) != len(selections) or len(times) != len(clinicians):
                raise ValueError("incomplete or duplicated source clinician roster")
            selected_by = {}
            for clinician, selection, time in zip(clinicians, selections, times, strict=True):
                selected = _optional_channel_decision(selection, field="ueo")
                if selected is None or _optional_float(time) is None:
                    raise ValueError("missing expert selection list or onset time")
                normalized = [_normalized_name(x) for x in selected]
                if len(normalized) != len(set(normalized)):
                    raise ValueError("duplicate selection after normalization")
                selected_by[clinician] = set(normalized)
            if set(group.annotator_code) != set(clinicians) or set(group.ueo_observed) != {"1"}:
                raise ValueError("canonical and raw expert rosters differ")
            if any(not x for x in group.individual_ueo_s):
                raise ValueError("canonical individual UEO unavailable")
            raw = load_recording(record, preload=False)
            try:
                usable, removed = _usable_channel_indices(root, rel, raw)
                good = [raw.ch_names[i] for i in usable]
                namespace = {_normalized_name(x) for x in good}
                if len(namespace) != len(good):
                    raise ValueError("duplicate normalized good-SEEG raw contacts")
                for clinician, selected in selected_by.items():
                    source_rows = group[group.annotator_code == clinician]
                    contacts = source_rows.channel_name.map(_normalized_name).tolist()
                    if len(contacts) != len(namespace) or set(contacts) != namespace:
                        raise ValueError("incomplete canonical expert-contact roster")
                    if selected - namespace:
                        raise ValueError("selected source contact outside verified good-SEEG raw namespace")
                    for item in source_rows.itertuples():
                        expected = _normalized_name(item.channel_name) in selected
                        if (item.onset == "1") != expected or (item.onset_observed == "1") != expected:
                            raise ValueError("raw source selection disagrees with canonical positive contact")
                try:
                    pairs = _verified_pairs(root, rel, good)
                except ValueError as exc:
                    if "all inferred bipolar pairs have a contact missing from electrodes.tsv" not in str(exc):
                        raise
                    pairs = []
                if not pairs:
                    exclusions.append({"patient_id": pid, "seizure_id": seizure, "recording": rel,
                                       "reason": "NO_VERIFIED_ADJACENT_PAIR", "detail": "electrode inventory contains no usable adjacent pair"})
                    continue
                pair_first = {_normalized_name(first) for _, first, _ in pairs}
                if len(pair_first) != len(pairs):
                    raise ValueError("ambiguous first-contact pair mapping")
                for item in removed:
                    exclusions.append({"patient_id": pid, "seizure_id": seizure, "recording": rel, **item})
                for contact in good:
                    if _normalized_name(contact) not in pair_first:
                        exclusions.append({"patient_id": pid, "seizure_id": seizure, "recording": rel, "channel_name": contact, "reason": "NO_VERIFIED_ADJACENT_NEXT_CONTACT"})
                for clinician, selected in selected_by.items():
                    source_rows = group[group.annotator_code == clinician]
                    for terminal in sorted(selected - pair_first):
                        exclusions.append({"patient_id": pid, "seizure_id": seizure, "recording": rel, "annotator_code": clinician, "channel_name": terminal, "reason": "SELECTED_TERMINAL_CONTACT_WITHOUT_VERIFIED_PAIR"})
                    exemplar = source_rows.iloc[0]
                    for pair, first, second in pairs:
                        output.append({"patient_id": pid, "seizure_id": seizure, "recording": rel, "annotator_code": clinician,
                                       "channel_name": pair, "first_contact": first, "second_contact": second,
                                       "onset": int(_normalized_name(first) in selected), "onset_observed": 1,
                                       "annotation_unit": "recorded_selection_first_contact", "negative_visibility_verified": 0,
                                       "spread": "", "spread_observed": 0, "spread_exclusion_reason": "OUT_OF_SCOPE",
                                       "individual_ueo_s": exemplar.individual_ueo_s, "consensus_ueo_s": exemplar.consensus_ueo_s,
                                       "seizure_type": exemplar.seizure_type, "validation_cohort": exemplar.validation_cohort})
            finally:
                raw.close()
        except Exception as exc:
            failures.append(f"{pid}/{seizure}: {exc}")
            exclusions.append({"patient_id": pid, "seizure_id": seizure, "recording": rel, "reason": "SEIZURE_MAPPING_FAILED", "detail": str(exc)})
            output = [row for row in output if (row["patient_id"], row["seizure_id"]) != (pid, seizure)]
    columns = ["patient_id", "seizure_id", "recording", "annotator_code", "channel_name", "first_contact", "second_contact", "onset", "onset_observed", "annotation_unit", "negative_visibility_verified", "spread", "spread_observed", "spread_exclusion_reason", "individual_ueo_s", "consensus_ueo_s", "seizure_type", "validation_cohort"]
    frame = pd.DataFrame(output, columns=columns)
    mixed = set()
    if not frame.empty:
        mixed = {pid for (pid, _, _), votes in frame.groupby(["patient_id", "seizure_id", "channel_name"]) if votes.onset.nunique() > 1}
    if len(mixed) < min_disagreement_patients:
        failures.append(f"only {len(mixed)} patients with mixed recorded selections; minimum {min_disagreement_patients}")
    patients = sorted(frame.patient_id.unique()) if not frame.empty else []
    if len(patients) < 5:
        failures.append("fewer than five patient-exclusive held-out folds")
    if not frame.empty:
        frame["outer_fold"] = frame.patient_id
        if frame.duplicated(["patient_id", "seizure_id", "annotator_code", "channel_name"]).any():
            failures.append("duplicate derived decision identity")
    gate = {"passed": not failures, "task": "exploratory recorded first-contact selection agreement, not clinical localization accuracy",
            "source_integrity": source_integrity,
            "hard_gate_failures": failures, "source_root": str(root), "source_annotations": str(source),
            "source_annotations_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "raw_annotations_sha256": hashlib.sha256(annotations_file.read_bytes()).hexdigest(),
            "participants_found": len(ids), "input_contact_rows": len(canonical),
            "input_seizures": canonical[["patient_id", "seizure_id"]].drop_duplicates().shape[0],
            "output_pair_vote_rows": len(frame), "output_patients": len(patients),
            "output_seizures": frame[["patient_id", "seizure_id"]].drop_duplicates().shape[0] if not frame.empty else 0,
            "mixed_selection_patients": len(mixed), "outer_folds": patients,
            "fold_plan": "leave one patient out: all seizures from held-out patient excluded from fitting",
            "negative_visibility_verified": False,
            "label_semantics": "1=source-listed first-contact onset selection; 0=not listed, not a verified negative clinical judgment",
            "spread_status": "out of scope", "exclusion_reasons": dict(Counter(item["reason"] for item in exclusions)), "exclusions": exclusions}
    return frame, gate


def write_selection_benchmark(frame: pd.DataFrame, gate: dict, output: str | Path, gate_path: str | Path) -> None:
    out, report = Path(output), Path(gate_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, sep="\t", index=False)
    gate["selection_annotations_path"] = str(out.resolve())
    gate["selection_annotations_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    report.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
