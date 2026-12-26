from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


RESULT_NOT_AVAILABLE = "RESULT_NOT_AVAILABLE"

REQUIRED_DATASET_REPORTS = (
    "pennsieve-530", "ds004100", "ds003029", "ds003876", "pennsieve-492", "pennepi"
)
REQUIRED_STUDY_REPORTS = (
    "primary_multirater_vs_majority", "external_ds004100", "external_ds003029",
    "external_ds003876", "ablation", "sensitivity", "uncertainty", "abstention",
    "domain_shift", "error_analysis",
)


def _safe(value: Any) -> str:
    if value is None:
        return RESULT_NOT_AVAILABLE
    if isinstance(value, float) and (value != value):
        return "NOT_ESTIMABLE"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _html_report(title: str, fields: dict[str, Any], *, notice: str) -> str:
    rows = "\n".join(
        f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(_safe(v))}</td></tr>"
        for k, v in fields.items()
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>"
        + html.escape(title)
        + "</title></head><body><h1>" + html.escape(title)
        + "</h1><p><strong>" + html.escape(notice)
        + "</strong></p><table>" + rows + "</table></body></html>"
    )


def write_dataset_report(dataset_key: str, payload: dict[str, Any] | None, *, root: Path = Path("reports")) -> Path:
    payload = payload or {}
    fields = {
        "source": payload.get("source", dataset_key),
        "version": payload.get("version"),
        "license": payload.get("license"),
        "fingerprint": payload.get("fingerprint"),
        "manifest": payload.get("manifest"),
        "patient_count": payload.get("patient_count"),
        "seizure_count": payload.get("seizure_count"),
        "recording_count": payload.get("recording_count"),
        "channel_distribution": payload.get("channel_distribution"),
        "sampling_distribution": payload.get("sampling_distribution"),
        "annotation_availability": payload.get("annotation_availability"),
        "coordinate_availability": payload.get("coordinate_availability"),
        "exclusions": payload.get("exclusions"),
        "qc_summary": payload.get("qc_summary"),
        "compatibility_profile": payload.get("compatibility_profile"),
        "status": payload.get("status", "NOT_STARTED"),
    }
    out_dir = root / "datasets" / dataset_key
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(fields, indent=2, sort_keys=True, default=str), encoding="utf-8")
    path = out_dir / "report.html"
    path.write_text(_html_report(
        f"NeuroConsensus dataset report — {dataset_key}", fields,
        notice="Research data lifecycle report. Missing evidence remains RESULT_NOT_AVAILABLE; no value is inferred.",
    ), encoding="utf-8")
    return path


def write_study_report(study_key: str, payload: dict[str, Any] | None, *, root: Path = Path("reports")) -> Path:
    payload = payload or {}
    fields = {
        "study": study_key,
        "status": payload.get("status", "NOT_STARTED"),
        "source_dataset": payload.get("source_dataset"),
        "target_dataset": payload.get("target_dataset"),
        "dataset_fingerprints": payload.get("dataset_fingerprints"),
        "fold_assignments": payload.get("fold_assignments"),
        "metrics": payload.get("metrics"),
        "calibration": payload.get("calibration"),
        "uncertainty": payload.get("uncertainty"),
        "abstention": payload.get("abstention"),
        "ood": payload.get("ood"),
        "exclusions": payload.get("exclusions"),
        "protocol_deviations": payload.get("protocol_deviations"),
    }
    out_dir = root / "studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{study_key}.json").write_text(json.dumps(fields, indent=2, sort_keys=True, default=str), encoding="utf-8")
    path = out_dir / f"{study_key}.html"
    path.write_text(_html_report(
        f"NeuroConsensus study report — {study_key}", fields,
        notice="Scientific results are populated only from stored run artifacts. Missing results are never fabricated.",
    ), encoding="utf-8")
    return path


def initialize_r1_report_tree(*, root: Path = Path("reports")) -> list[Path]:
    paths = [write_dataset_report(key, None, root=root) for key in REQUIRED_DATASET_REPORTS]
    paths += [write_study_report(key, None, root=root) for key in REQUIRED_STUDY_REPORTS]
    return paths
