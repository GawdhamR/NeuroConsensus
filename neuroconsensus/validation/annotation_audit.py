"""Audit saved source annotations and explicitly migrate their historical time axis.

No label, observation flag, patient identity, or clinician denominator is changed.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import median


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite annotation timestamp")
    return number


def migrate_historical_times(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        raise ValueError("empty annotation table")
    if any("source_individual_ueo_s_since_implant" in row for row in rows):
        raise ValueError("table already has explicit individual-time provenance; refuse double migration")
    result = []
    for row in rows:
        # Recognize the historical importer rather than applying an offset to
        # an arbitrary annotation table with an unknown time convention.
        if row["annotation_unit"] != "contact" or row["negative_visibility_verified"] != "0":
            raise ValueError("migration requires the historical unverified-contact table")
        consensus = _finite(row["consensus_ueo_s"])
        native_consensus = _finite(row["source_consensus_ueo_s_since_implant"])
        if not math.isclose(_finite(row["spread_time_s"]), consensus + 10, abs_tol=1e-6):
            raise ValueError("table does not match the historical consensus-spread timestamp schema")
        out = dict(row)
        native = row["individual_ueo_s"].strip()
        out["source_individual_ueo_s_since_implant"] = native
        onset = consensus + _finite(native) - native_consensus if native else None
        out["individual_ueo_s"] = str(onset) if onset is not None else ""
        out["spread_time_s"] = str(onset + 10) if onset is not None else ""
        out["spread_window_end_s"] = str(onset + 11) if onset is not None else ""
        out["time_reference"] = "recording_start"
        out["annotation_schema_version"] = "2"
        result.append(out)
    return result


def audit_annotations(rows: list[dict[str, str]]) -> dict:
    seen = set()
    experts = defaultdict(set)
    timings = defaultdict(dict)
    types = {}
    labels = {"onset": Counter(), "spread": Counter()}
    for row in rows:
        key = (row["patient_id"], row["seizure_id"])
        identity = (*key, row["annotator_code"], row["channel_name"])
        if identity in seen:
            raise ValueError(f"duplicate expert-contact identity: {identity}")
        seen.add(identity)
        if key in types and types[key] != row["seizure_type"]:
            raise ValueError("conflicting seizure type")
        types[key] = row["seizure_type"]
        experts[key].add(row["annotator_code"])
        native = row.get("source_individual_ueo_s_since_implant", "").strip()
        if native:
            t = _finite(native)
            prior = timings[key].get(row["annotator_code"])
            if prior is not None and not math.isclose(prior, t, abs_tol=1e-6):
                raise ValueError("conflicting individual expert onset times")
            timings[key][row["annotator_code"]] = t
        for target in labels:
            value = row[target].strip()
            if value not in {"", "0", "1"}:
                raise ValueError("unsupported label value")
            labels[target][{"": "unknown", "0": "explicit_negative", "1": "explicit_positive"}[value]] += 1
    temporal = []
    for key, ts in timings.items():
        values = list(ts.values())
        center = median(values)
        temporal.append({
            "patient_id": key[0], "seizure_id": key[1], "experts_with_onset": len(values),
            "onset_range_s": max(values) - min(values),
            "mean_absolute_deviation_from_median_s": sum(abs(x - center) for x in values) / len(values),
        })
    centers = Counter("HUP" if patient.startswith("HUP") else "CHOP" for patient, _ in types)
    return {
        "scope": "Descriptive annotation audit; no predictions or clinical accuracy",
        "rows": len(rows), "participants": len({r["patient_id"] for r in rows}),
        "seizures": len(types), "seizures_by_center": dict(centers),
        "seizures_by_type": dict(Counter(types.values())),
        "expert_list_count_distribution": dict(Counter(str(len(e)) for e in experts.values())),
        "label_counts": {target: dict(counts) for target, counts in labels.items()},
        "negative_labels_added": 0,
        "review_visibility_verified": False,
        "temporal_disagreement": temporal,
        "temporal_disagreement_note": "Timing variation is observed; it does not resolve channel-label visibility or measure model accuracy.",
        "median_expert_onset_range_s": median(t["onset_range_s"] for t in temporal) if temporal else None,
        "median_seizure_mean_absolute_deviation_s": median(t["mean_absolute_deviation_from_median_s"] for t in temporal) if temporal else None,
    }
