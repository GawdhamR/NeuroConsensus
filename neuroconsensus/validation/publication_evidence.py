"""Inventory publication evidence without converting file presence into validation.

This audit does not certify clinical performance or authorize model training.
All reported cohort figures are historical observations from the saved report.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def audit_publication_evidence(root: Path) -> dict:
    sources: dict[str, dict] = {}

    def read(relative: str) -> dict | list | None:
        path = root / relative
        if not path.is_file():
            sources[relative] = {"present": False}
            return None
        raw = path.read_bytes()
        sources[relative] = {
            "present": True,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return json.loads(raw)

    cohort = read("reports/datasets/pennsieve-530/cohort-preflight.json") or {}
    traces = read("reports/phase3/trace-inspection/inspection-inventory.json") or []
    studies = {}
    for name in ("primary_multirater_vs_majority", "external_ds004100", "external_ds003029", "external_ds003876"):
        report = read(f"reports/studies/{name}.json") or {}
        studies[name] = {
            "reported_status": report.get("status", "MISSING"),
            "metrics_present": bool(report.get("metrics")),
            "independently_verified": False,
        }
    blockers = list(cohort.get("hard_gate_failures", []))
    if not cohort or cohort.get("passed") is not True:
        blockers.append("Complete-cohort preflight has not passed.")
    if cohort.get("annotation_unit") != "bipolar":
        blockers.append("Contact annotations do not resolve the frozen bipolar prediction target.")
    for name, study in studies.items():
        if not study["metrics_present"]:
            blockers.append(f"No measured results available for {name}.")
    blockers.extend([
        "Independent review of scientific evidence and waveform quality remains required.",
        "No inspected evidence establishes outcome-based or prospective clinical accuracy.",
    ])
    return {
        "schema_version": 1,
        "scope": "Saved-evidence inventory; not an independent raw-data rerun or clinical certification",
        "clinical_accuracy": {"status": "NOT_ESTABLISHED", "value": None},
        "publication_claim_review": "REQUIRED",
        "confirmatory_training_eligible_from_saved_report": bool(
            cohort.get("passed") is True
            and not cohort.get("hard_gate_failures")
            and cohort.get("annotation_unit") == "bipolar"
            and cohort.get("expert_denominator_status") == "explicit bipolar decisions"
        ),
        "observed_cohort": {key: cohort.get(key) for key in (
            "participants_found", "seizures_found", "recordings_found",
            "total_recording_duration_s", "sampling_rate_distribution",
            "annotation_unit", "expert_denominator_status", "disagreement_patient_count",
        )},
        "logged_exclusion_count": len(cohort.get("exclusions", [])),
        "trace_example_count": len(traces),
        "studies": studies,
        "blockers": blockers,
        "sources": sources,
    }
