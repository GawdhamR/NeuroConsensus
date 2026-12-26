from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AuditIssue:
    code: str
    severity: str
    message: str
    path: str | None = None


@dataclass
class DatasetAudit:
    root: str
    patients: int = 0
    seizures: int = 0
    recording_files: int = 0
    channel_sidecars: int = 0
    electrode_sidecars: int = 0
    event_sidecars: int = 0
    annotation_files: int = 0
    bad_channels: int = 0
    sampling_frequencies_hz: list[float] = field(default_factory=list)
    recording_durations_s: list[float] = field(default_factory=list)
    coordinate_rows: int = 0
    coordinate_space_files: int = 0
    onset_positive_votes: int | None = None
    spread_positive_votes: int | None = None
    annotator_count_range: tuple[int, int] | None = None
    annotation_rows: int = 0
    missing_onset_annotations: int = 0
    missing_spread_annotations: int = 0
    onset_annotation_conflicts: int = 0
    spread_annotation_conflicts: int = 0
    class_balance: dict[str, float] = field(default_factory=dict)
    seizure_type_counts: dict[str, int] = field(default_factory=dict)
    checksums: dict[str, str] = field(default_factory=dict)
    issues: list[AuditIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict:
        d = asdict(self); d["passed"] = self.passed; return d


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _subject_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    return "unknown-subject"


def audit_bids(root: str | Path, *, deep_hash: bool = False, inspect_recordings: bool = True) -> DatasetAudit:
    root = Path(root)
    if not root.is_dir(): raise FileNotFoundError(root)
    audit = DatasetAudit(str(root.resolve()))
    if not (root / "dataset_description.json").exists():
        audit.issues.append(AuditIssue("MISSING_DATASET_DESCRIPTION", "error", "dataset_description.json is required"))
    participants = root / "participants.tsv"
    if participants.exists():
        rows = _read_tsv(participants)
        ids = [r.get("participant_id", "") for r in rows if r.get("participant_id")]
        audit.patients = len(set(ids))
        if len(ids) != len(set(ids)):
            audit.issues.append(AuditIssue("DUPLICATE_PATIENT", "error", "participants.tsv contains duplicate participant_id values", str(participants)))
    else:
        audit.patients = len(list(root.glob("sub-*")))
        audit.issues.append(AuditIssue("MISSING_PARTICIPANTS_TSV", "warning", "participants.tsv is missing"))

    recs: list[Path] = []
    for ext in ("*.edf", "*.bdf", "*.vhdr", "*.set"):
        recs.extend(root.rglob(ext))
    recs = sorted(set(recs)); audit.recording_files = len(recs)
    channel_files = sorted(root.rglob("*_channels.tsv")); audit.channel_sidecars = len(channel_files)
    electrode_files = sorted(root.rglob("*_electrodes.tsv")); audit.electrode_sidecars = len(electrode_files)
    events = sorted(root.rglob("*_events.tsv")); audit.event_sidecars = len(events)
    audit.coordinate_space_files = len(list(root.rglob("*_coordsystem.json")))

    seen_channel_keys: set[tuple[str, str]] = set()
    sfreqs: set[float] = set()
    for chfile in channel_files:
        try:
            rows = _read_tsv(chfile)
        except UnicodeDecodeError:
            audit.issues.append(AuditIssue("INVALID_TSV_ENCODING", "error", "channels sidecar is not UTF-8", str(chfile))); continue
        subject = _subject_from_path(chfile)
        for row in rows:
            name = (row.get("name") or "").strip()
            key = (str(chfile.relative_to(root)), name)
            if key in seen_channel_keys:
                audit.issues.append(AuditIssue("DUPLICATE_CHANNEL", "error", f"duplicate channel row: {name}", str(chfile)))
            seen_channel_keys.add(key)
            if (row.get("status") or "").strip().lower() == "bad": audit.bad_channels += 1
            sf = (row.get("sampling_frequency") or "").strip()
            if sf and sf.lower() != "n/a":
                try: sfreqs.add(float(sf))
                except ValueError: audit.issues.append(AuditIssue("INVALID_SAMPLING_FREQUENCY", "error", f"invalid sampling frequency {sf!r}", str(chfile)))
            ctype = (row.get("type") or "").strip().lower()
            if not name or not ctype:
                audit.issues.append(AuditIssue("MISSING_CHANNEL_METADATA", "warning", "channel row lacks name or type", str(chfile)))
        if not rows:
            audit.issues.append(AuditIssue("EMPTY_CHANNELS_TSV", "error", "channels.tsv is empty", str(chfile)))

    seizure_keys: set[tuple[str, str]] = set()
    for ev in events:
        try: rows = _read_tsv(ev)
        except UnicodeDecodeError:
            audit.issues.append(AuditIssue("INVALID_TSV_ENCODING", "error", "events sidecar is not UTF-8", str(ev))); continue
        subject = _subject_from_path(ev)
        for row_index, row in enumerate(rows, start=2):
            trial = (row.get("trial_type") or row.get("event_type") or "").lower()
            if "seiz" not in trial and "ictal" not in trial and not row.get("seizure_id"): continue
            seizure_id = (row.get("seizure_id") or f"{ev.name}:{row.get('onset','?')}:{row_index}").strip()
            key = (subject, seizure_id)
            if key in seizure_keys:
                audit.issues.append(AuditIssue("DUPLICATE_SEIZURE", "error", f"duplicate seizure identifier {seizure_id} for {subject}", str(ev)))
            seizure_keys.add(key)
            onset = (row.get("onset") or "").strip()
            if not onset or onset.lower() == "n/a":
                audit.issues.append(AuditIssue("MISSING_SEIZURE_TIMING", "error", f"seizure {seizure_id} has no onset", str(ev)))
            else:
                try: float(onset)
                except ValueError: audit.issues.append(AuditIssue("INVALID_SEIZURE_TIMING", "error", f"invalid onset {onset!r}", str(ev)))
    audit.seizures = len(seizure_keys)

    for ef in electrode_files:
        try: rows = _read_tsv(ef)
        except UnicodeDecodeError:
            audit.issues.append(AuditIssue("INVALID_TSV_ENCODING", "error", "electrodes sidecar is not UTF-8", str(ef))); continue
        names=[]
        for row in rows:
            names.append((row.get("name") or "").strip()); audit.coordinate_rows += 1
            xyz=[(row.get(k) or "").strip() for k in ("x","y","z")]
            if any(v.lower() in {"","n/a","nan"} for v in xyz):
                audit.issues.append(AuditIssue("MISSING_COORDINATE", "warning", f"electrode {(row.get('name') or '?')} lacks a complete coordinate", str(ef)))
            else:
                try: [float(v) for v in xyz]
                except ValueError: audit.issues.append(AuditIssue("INVALID_COORDINATE", "error", "electrode coordinate is non-numeric", str(ef)))
        if len(names) != len(set(names)):
            audit.issues.append(AuditIssue("DUPLICATE_ELECTRODE", "error", "electrodes.tsv contains duplicate names", str(ef)))

    contract = root / "neuroconsensus_annotations.tsv"
    annotation_candidates = list(root.rglob("*annot*.tsv")) + list(root.rglob("*expert*.tsv"))
    audit.annotation_files = len(set(annotation_candidates))
    if contract.exists():
        try:
            rows = _read_tsv(contract)
            audit.annotation_rows = len(rows)
            keys=[]; onset_sum=spread_sum=0; onset_n=spread_n=0; per_seizure: dict[tuple[str,str], set[str]] = {}
            onset_by_contact: dict[tuple[str,str,str], list[bool]] = {}
            spread_by_contact: dict[tuple[str,str,str], list[bool]] = {}
            seizure_types: Counter[str] = Counter()
            recordings = {str(p.relative_to(root)) for p in recs}
            for r in rows:
                key=(r.get("patient_id",""),r.get("seizure_id",""),r.get("annotator_code",""),r.get("channel_name",""))
                keys.append(key)
                per_seizure.setdefault((key[0],key[1]),set()).add(key[2])
                ckey=(key[0],key[1],key[3])
                onset_raw=(r.get("onset") or "").strip().lower()
                spread_raw=(r.get("spread") or "").strip().lower()
                if onset_raw in {"1","true","yes","0","false","no"}:
                    value=onset_raw in {"1","true","yes"}; onset_sum += int(value); onset_n += 1
                    onset_by_contact.setdefault(ckey,[]).append(value)
                else:
                    audit.missing_onset_annotations += 1
                if spread_raw in {"1","true","yes","0","false","no"}:
                    value=spread_raw in {"1","true","yes"}; spread_sum += int(value); spread_n += 1
                    spread_by_contact.setdefault(ckey,[]).append(value)
                else:
                    audit.missing_spread_annotations += 1
                seizure_type=(r.get("seizure_type") or "unknown").strip() or "unknown"
                seizure_types[(key[0],key[1],seizure_type)] += 1
                if not (r.get("consensus_ueo_s") or "").strip():
                    audit.issues.append(AuditIssue("MISSING_CONSENSUS_UEO", "error", "annotation row lacks consensus UEO", str(contract)))
                recording=(r.get("recording") or "").strip()
                if not recording or recording not in recordings:
                    audit.issues.append(AuditIssue("ANNOTATION_RECORDING_NOT_FOUND", "error", f"annotation recording does not map exactly: {recording!r}", str(contract)))
            if len(keys) != len(set(keys)):
                audit.issues.append(AuditIssue("DUPLICATE_ANNOTATION_ROW", "error", "duplicate patient/seizure/annotator/channel annotation rows", str(contract)))
            audit.onset_positive_votes=onset_sum; audit.spread_positive_votes=spread_sum
            audit.onset_annotation_conflicts=sum(1 for v in onset_by_contact.values() if len(set(v))>1)
            audit.spread_annotation_conflicts=sum(1 for v in spread_by_contact.values() if len(set(v))>1)
            audit.class_balance={
                "onset_positive_vote_fraction": onset_sum/onset_n if onset_n else float("nan"),
                "spread_positive_vote_fraction": spread_sum/spread_n if spread_n else float("nan"),
            }
            unique_types: Counter[str] = Counter()
            for patient, seizure, seizure_type in seizure_types:
                unique_types[seizure_type] += 1
            audit.seizure_type_counts=dict(unique_types)
            counts=[len(v) for v in per_seizure.values() if v]
            if counts: audit.annotator_count_range=(min(counts),max(counts))
        except (UnicodeDecodeError, ValueError) as exc:
            audit.issues.append(AuditIssue("INVALID_ANNOTATION_CONTRACT", "error", str(exc), str(contract)))
    else:
        audit.issues.append(AuditIssue("CANONICAL_ANNOTATIONS_UNAVAILABLE", "warning", "dataset-specific expert annotations have not yet been canonicalized"))

    if inspect_recordings:
        from neuroconsensus.io.mne_loader import load_recording
        for rec in recs:
            try:
                raw = load_recording(rec, preload=False)
                sfreqs.add(float(raw.info["sfreq"])); audit.recording_durations_s.append(float(raw.times[-1]) if raw.n_times else 0.0)
            except Exception as exc:
                audit.issues.append(AuditIssue("RECORDING_UNREADABLE", "error", f"{exc.__class__.__name__}: {exc}", str(rec)))
    audit.sampling_frequencies_hz = sorted(sfreqs)

    if audit.recording_files == 0: audit.issues.append(AuditIssue("NO_RECORDINGS", "error", "no EDF/BrainVision/EEGLAB recordings found"))
    if audit.channel_sidecars == 0: audit.issues.append(AuditIssue("NO_CHANNELS_TSV", "error", "no channels.tsv sidecars found"))
    if audit.event_sidecars == 0: audit.issues.append(AuditIssue("NO_EVENTS_TSV", "error", "no events.tsv sidecars found"))
    if audit.electrode_sidecars == 0: audit.issues.append(AuditIssue("NO_ELECTRODES_TSV", "warning", "electrode coordinate sidecars are unavailable"))
    elif audit.coordinate_space_files == 0: audit.issues.append(AuditIssue("NO_COORDSYSTEM_JSON", "warning", "electrode coordinates exist but coordinate-system metadata are unavailable"))
    if deep_hash:
        candidates = recs + events + channel_files + electrode_files + ([contract] if contract.exists() else [])
        for path in sorted(set(candidates)):
            audit.checksums[str(path.relative_to(root))] = _hash(path)
    return audit


def write_audit(audit: DatasetAudit, json_path: str | Path, html_path: str | Path) -> None:
    Path(json_path).write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
    issues = "".join(f"<li><strong>{i.severity}</strong> {i.code}: {i.message}</li>" for i in audit.issues) or "<li>None</li>"
    html = f"""<!doctype html><meta charset='utf-8'><title>NeuroConsensus Dataset Audit</title>
<h1>Dataset audit</h1><p><b>Status:</b> {'PASS' if audit.passed else 'FAIL'}</p>
<ul><li>Patients: {audit.patients}</li><li>Seizures detected: {audit.seizures}</li><li>Recordings: {audit.recording_files}</li><li>channels.tsv: {audit.channel_sidecars}</li><li>electrodes.tsv: {audit.electrode_sidecars}</li><li>Bad channels: {audit.bad_channels}</li><li>Sampling frequencies: {audit.sampling_frequencies_hz}</li></ul>
<h2>Issues</h2><ul>{issues}</ul><p>Research use only; this audit does not establish clinical validity.</p>"""
    Path(html_path).write_text(html, encoding="utf-8")
