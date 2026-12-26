from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import spectrogram, welch

from neuroconsensus.io.bids_audit import audit_bids
from neuroconsensus.io.mne_loader import load_recording
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs


@dataclass(frozen=True)
class PreflightResult:
    dataset_root: str
    patient_id: str
    selection_rule: str
    passed_automated: bool
    manual_signoff_required: bool
    checks: dict[str, Any]
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_root": self.dataset_root,
            "patient_id": self.patient_id,
            "selection_rule": self.selection_rule,
            "passed_automated": self.passed_automated,
            "manual_signoff_required": self.manual_signoff_required,
            "checks": self.checks,
            "warnings": self.warnings,
            "errors": self.errors,
        }


def _first_existing(patient_root: Path, patterns: tuple[str, ...]) -> Path | None:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(patient_root.rglob(pattern))
    return sorted(set(paths))[0] if paths else None


def _tsv(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def _numeric(series: pd.Series) -> list[float]:
    out: list[float] = []
    for value in series:
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            out.append(x)
    return out


def select_preflight_patient(root: str | Path, explicit_patient: str | None = None) -> tuple[str, str]:
    root = Path(root)
    candidates = sorted(p.name.removeprefix("sub-") for p in root.glob("sub-*") if p.is_dir())
    if explicit_patient:
        patient = explicit_patient.removeprefix("sub-")
        if patient not in candidates:
            raise ValueError(f"preflight patient sub-{patient} does not exist")
        return patient, "explicit patient supplied before inspection"
    if not candidates:
        raise ValueError("no BIDS subject directories are available for preflight")
    return candidates[0], "lexicographically first BIDS subject, fixed independently of signal/model outcomes"


def run_preflight(root: str | Path, *, patient: str | None = None, preview_seconds: float = 60.0) -> PreflightResult:
    """Run bounded engineering checks for one deterministically selected BIDS patient.

    This is intentionally an automated preflight only. It never auto-asserts a human/manual signoff.
    The preview reads a bounded signal segment and records numerical summaries rather than exporting
    an entire recording.
    """
    root = Path(root).resolve()
    selected, rule = select_preflight_patient(root, patient)
    patient_root = root / f"sub-{selected}"
    warnings: list[str] = []
    errors: list[str] = []

    dataset_audit = audit_bids(root, deep_hash=False, inspect_recordings=False)
    if not dataset_audit.passed:
        errors.append("dataset structural audit has one or more error-severity findings")

    recording = _first_existing(patient_root, ("*.edf", "*.bdf", "*.vhdr", "*.set"))
    if recording is None:
        errors.append("selected patient has no supported intracranial recording")
        return PreflightResult(
            dataset_root=str(root), patient_id=selected, selection_rule=rule,
            passed_automated=False, manual_signoff_required=True,
            checks={"dataset_audit": dataset_audit.to_dict()}, warnings=warnings, errors=errors,
        )

    channels_path = _first_existing(patient_root, ("*_channels.tsv",))
    events_path = _first_existing(patient_root, ("*_events.tsv",))
    electrodes_path = _first_existing(patient_root, ("*_electrodes.tsv",))
    coordsystem_path = _first_existing(patient_root, ("*_coordsystem.json",))
    channels = _tsv(channels_path)
    events = _tsv(events_path)
    electrodes = _tsv(electrodes_path)

    if channels.empty:
        errors.append("channels.tsv missing or empty for selected patient")
    if events.empty:
        errors.append("events.tsv missing or empty for selected patient")
    if electrodes.empty:
        warnings.append("electrode coordinates unavailable for selected patient")
    if coordsystem_path is None:
        warnings.append("coordinate system metadata unavailable; spatial rendering must remain disabled")

    raw = load_recording(recording, preload=False)
    sfreq = float(raw.info["sfreq"])
    duration = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
    if not np.isfinite(sfreq) or sfreq <= 0:
        errors.append("recording sampling frequency is invalid")
    if duration <= 0:
        errors.append("recording duration is zero")

    preview_n = int(min(raw.n_times, max(1, round(preview_seconds * sfreq))))
    pick_count = min(8, len(raw.ch_names))
    data = raw.get_data(picks=list(range(pick_count)), start=0, stop=preview_n)
    finite = np.isfinite(data)
    if not finite.all():
        errors.append("bounded signal preview contains NaN/Inf values")
    safe = np.where(finite, data, 0.0)
    flat_channels = int(sum(float(np.ptp(row)) <= np.finfo(float).eps for row in safe))
    trace_count = min(4, safe.shape[0])
    trace_points = min(800, safe.shape[1]) if safe.ndim == 2 else 0
    if trace_points >= 2:
        trace_idx = np.unique(np.linspace(0, safe.shape[1] - 1, trace_points).astype(int))
        trace_preview = {
            "time_s": (trace_idx / sfreq).astype(float).tolist(),
            "channels": [
                {"name": raw.ch_names[i], "values": safe[i, trace_idx].astype(float).tolist()}
                for i in range(trace_count)
            ],
            "bounded_and_downsampled": True,
        }
    else:
        trace_preview = {"time_s": [], "channels": [], "bounded_and_downsampled": True}
    if flat_channels:
        warnings.append(f"{flat_channels} preview channels are flat")

    line_length = np.mean(np.abs(np.diff(safe, axis=1)), axis=1) if safe.shape[1] > 1 else np.zeros(safe.shape[0])
    nperseg = min(max(16, int(round(sfreq * 2))), safe.shape[1]) if safe.shape[1] else 0
    psd_summary: dict[str, Any] = {"available": False}
    spectrogram_summary: dict[str, Any] = {"available": False}
    if nperseg >= 16 and safe.size:
        frequencies, power = welch(safe, fs=sfreq, nperseg=nperseg, axis=1)
        psd_pick = np.unique(np.linspace(0, len(frequencies) - 1, min(240, len(frequencies))).astype(int))
        psd_summary = {
            "available": True,
            "frequency_bins": int(len(frequencies)),
            "frequency_min_hz": float(frequencies[0]),
            "frequency_max_hz": float(frequencies[-1]),
            "median_total_power": float(np.median(np.trapezoid(power, frequencies, axis=1))),
            "preview_frequency_hz": frequencies[psd_pick].astype(float).tolist(),
            "preview_power": power[0, psd_pick].astype(float).tolist(),
            "preview_channel": raw.ch_names[0],
        }
        f_s, t_s, sxx = spectrogram(safe[0], fs=sfreq, nperseg=nperseg)
        fi = np.unique(np.linspace(0, len(f_s) - 1, min(64, len(f_s))).astype(int)) if len(f_s) else np.array([], dtype=int)
        ti = np.unique(np.linspace(0, len(t_s) - 1, min(80, len(t_s))).astype(int)) if len(t_s) else np.array([], dtype=int)
        log_sxx = np.log10(np.maximum(sxx[np.ix_(fi, ti)], np.finfo(float).tiny)) if fi.size and ti.size else np.empty((0, 0))
        spectrogram_summary = {
            "available": True,
            "frequency_bins": int(len(f_s)),
            "time_bins": int(len(t_s)),
            "max_frequency_hz": float(f_s[-1]) if len(f_s) else None,
            "median_power": float(np.median(sxx)) if sxx.size else None,
            "preview_frequency_hz": f_s[fi].astype(float).tolist(),
            "preview_time_s": t_s[ti].astype(float).tolist(),
            "preview_log10_power": log_sxx.astype(float).tolist(),
            "preview_channel": raw.ch_names[0],
        }
    else:
        warnings.append("recording preview is too short for bounded PSD/spectrogram checks")

    channel_names = [str(x) for x in channels.get("name", pd.Series(dtype=str)).tolist() if str(x)]
    bad_count = int(sum(str(x).lower() == "bad" for x in channels.get("status", pd.Series(dtype=str)).tolist()))
    valid_pairs = longitudinal_bipolar_pairs([
        name for name, status in zip(
            channel_names,
            channels.get("status", pd.Series(["good"] * len(channel_names))).tolist(),
            strict=False,
        ) if str(status).lower() != "bad"
    ]) if channel_names else []
    if channel_names and not valid_pairs:
        warnings.append("no valid longitudinal bipolar pairs reconstructed from the selected channels.tsv")

    onset_values: list[float] = []
    if not events.empty and "onset" in events:
        onset_values = _numeric(events["onset"])
    if not onset_values:
        warnings.append("no numeric event onset markers found in selected patient events.tsv")

    coordinate_space: dict[str, Any] | None = None
    if coordsystem_path is not None:
        try:
            coordinate_space = json.loads(coordsystem_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"coordsystem.json cannot be parsed: {exc}")

    coordinate_rows = 0
    coordinate_complete = 0
    if not electrodes.empty:
        coordinate_rows = len(electrodes)
        if all(k in electrodes for k in ("x", "y", "z")):
            for row in electrodes[["x", "y", "z"]].to_dict(orient="records"):
                try:
                    xyz = [float(row[k]) for k in ("x", "y", "z")]
                except (TypeError, ValueError):
                    continue
                if all(np.isfinite(x) for x in xyz):
                    coordinate_complete += 1

    checks = {
        "dataset_audit": {
            "passed": dataset_audit.passed,
            "issue_codes": [x.code for x in dataset_audit.issues],
        },
        "recording": {
            "relative_path": str(recording.relative_to(root)),
            "format": recording.suffix.lower(),
            "sampling_frequency_hz": sfreq,
            "duration_s": duration,
            "channel_count": len(raw.ch_names),
            "preview_seconds": float(preview_n / sfreq) if sfreq else 0.0,
            "preview_channels": raw.ch_names[:pick_count],
            "preview_min": float(np.min(safe)) if safe.size else None,
            "preview_max": float(np.max(safe)) if safe.size else None,
            "flat_channels": flat_channels,
            "line_length_mean_by_preview_channel": {
                name: float(value) for name, value in zip(raw.ch_names[:pick_count], line_length, strict=True)
            },
        },
        "channels": {
            "sidecar": str(channels_path.relative_to(root)) if channels_path else None,
            "rows": len(channels),
            "bad_channels": bad_count,
            "valid_bipolar_pairs": len(valid_pairs),
            "representative_pairs": [pair[0] for pair in valid_pairs[:10]],
        },
        "events": {
            "sidecar": str(events_path.relative_to(root)) if events_path else None,
            "rows": len(events),
            "numeric_onsets": len(onset_values),
            "first_onset_s": min(onset_values) if onset_values else None,
        },
        "coordinates": {
            "electrodes_sidecar": str(electrodes_path.relative_to(root)) if electrodes_path else None,
            "rows": coordinate_rows,
            "complete_xyz_rows": coordinate_complete,
            "coordsystem_sidecar": str(coordsystem_path.relative_to(root)) if coordsystem_path else None,
            "coordinate_system_metadata": coordinate_space,
        },
        "bounded_raw_trace_preview": trace_preview,
        "psd": psd_summary,
        "spectrogram": spectrogram_summary,
        "manual_review_items": [
            "raw trace morphology and units",
            "reference and montage appropriateness",
            "seizure marker and annotation alignment",
            "artifact handling",
            "coordinate-space provenance before spatial use",
        ],
    }
    return PreflightResult(
        dataset_root=str(root), patient_id=selected, selection_rule=rule,
        passed_automated=not errors, manual_signoff_required=True,
        checks=checks, warnings=warnings, errors=errors,
    )


def _line_svg(x: list[float], series: list[tuple[str, list[float]]], *, width: int = 900, height: int = 260) -> str:
    if len(x) < 2 or not series:
        return "<p>Preview unavailable.</p>"
    xmin, xmax = min(x), max(x)
    if xmax <= xmin:
        return "<p>Preview unavailable.</p>"
    margin = 28
    usable_h = height - 2 * margin
    lane_h = usable_h / max(1, len(series))
    polylines: list[str] = []
    labels: list[str] = []
    for lane, (name, values) in enumerate(series):
        arr = np.asarray(values, dtype=float)
        if arr.size != len(x):
            continue
        med = float(np.nanmedian(arr)); scale = float(np.nanmax(np.abs(arr - med)))
        if not np.isfinite(scale) or scale <= np.finfo(float).eps:
            scale = 1.0
        center = margin + (lane + 0.5) * lane_h
        points = []
        for xv, yv in zip(x, arr, strict=True):
            px = margin + (float(xv) - xmin) / (xmax - xmin) * (width - 2 * margin)
            py = center - ((float(yv) - med) / scale) * lane_h * 0.38
            points.append(f"{px:.1f},{py:.1f}")
        polylines.append(f"<polyline fill='none' stroke='currentColor' stroke-width='1' points='{' '.join(points)}'/>")
        labels.append(f"<text x='4' y='{center:.1f}' font-size='10'>{html.escape(name)}</text>")
    return f"<svg viewBox='0 0 {width} {height}' width='100%' role='img' aria-label='bounded signal preview'><rect width='100%' height='100%' fill='white'/>{''.join(polylines)}{''.join(labels)}</svg>"


def _spectrogram_svg(spec: dict[str, Any], *, width: int = 900, height: int = 280) -> str:
    matrix = np.asarray(spec.get("preview_log10_power", []), dtype=float)
    if matrix.ndim != 2 or matrix.size == 0:
        return "<p>Spectrogram preview unavailable.</p>"
    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0:
        return "<p>Spectrogram preview unavailable.</p>"
    lo, hi = float(np.quantile(finite, 0.05)), float(np.quantile(finite, 0.95))
    if hi <= lo:
        hi = lo + 1.0
    rows, cols = matrix.shape
    cell_w = width / cols; cell_h = height / rows
    rects: list[str] = []
    for r in range(rows):
        for c in range(cols):
            value = matrix[r, c]
            norm = 0.0 if not np.isfinite(value) else float(np.clip((value - lo) / (hi - lo), 0, 1))
            shade = int(round(255 * (1.0 - norm)))
            rects.append(f"<rect x='{c*cell_w:.2f}' y='{(rows-1-r)*cell_h:.2f}' width='{cell_w+0.3:.2f}' height='{cell_h+0.3:.2f}' fill='rgb({shade},{shade},{shade})'/>")
    return f"<svg viewBox='0 0 {width} {height}' width='100%' role='img' aria-label='bounded spectrogram preview'>{''.join(rects)}</svg>"


def write_preflight_report(result: PreflightResult, *, json_path: Path, html_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    warnings = "".join(f"<li>{html.escape(x)}</li>" for x in result.warnings) or "<li>None</li>"
    errors = "".join(f"<li>{html.escape(x)}</li>" for x in result.errors) or "<li>None</li>"
    rec = result.checks.get("recording", {})
    channels = result.checks.get("channels", {})
    events = result.checks.get("events", {})
    coords = result.checks.get("coordinates", {})
    trace = result.checks.get("bounded_raw_trace_preview", {})
    psd = result.checks.get("psd", {})
    spec = result.checks.get("spectrogram", {})
    trace_svg = _line_svg(
        trace.get("time_s", []),
        [(str(ch.get("name", "channel")), ch.get("values", [])) for ch in trace.get("channels", [])],
    )
    psd_svg = _line_svg(
        psd.get("preview_frequency_hz", []),
        [(str(psd.get("preview_channel", "channel")), psd.get("preview_power", []))],
        height=220,
    )
    spectrogram_svg = _spectrogram_svg(spec)
    body = f"""<!doctype html><html><head><meta charset='utf-8'><title>NeuroConsensus patient preflight</title></head><body>
<h1>One-patient real-data engineering preflight</h1>
<p><b>Patient:</b> {html.escape(result.patient_id)} | <b>Automated gate:</b> {'PASS' if result.passed_automated else 'FAIL'}</p>
<p><b>Selection rule:</b> {html.escape(result.selection_rule)}</p>
<p><b>Manual signoff:</b> REQUIRED. Automated PASS is not a manual approval.</p>
<ul><li>Recording: {html.escape(str(rec.get('relative_path')))}</li><li>Sampling: {rec.get('sampling_frequency_hz')} Hz</li><li>Duration: {rec.get('duration_s')} s</li><li>Channels: {rec.get('channel_count')}</li><li>Valid bipolar pairs: {channels.get('valid_bipolar_pairs')}</li><li>Event onsets: {events.get('numeric_onsets')}</li><li>Complete coordinates: {coords.get('complete_xyz_rows')}/{coords.get('rows')}</li></ul>
<h2>Bounded raw trace preview</h2>{trace_svg}
<h2>Power spectral density preview</h2>{psd_svg}
<h2>Spectrogram preview</h2>{spectrogram_svg}
<p>Visuals are bounded/downsampled engineering previews only; the full recording is never embedded in this report.</p>
<h2>Warnings</h2><ul>{warnings}</ul><h2>Errors</h2><ul>{errors}</ul>
<p>Research use only. Predictions are not diagnosis, biological ground truth, or surgical recommendations.</p>
</body></html>"""
    html_path.write_text(body, encoding="utf-8")
