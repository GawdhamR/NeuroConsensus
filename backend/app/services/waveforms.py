from __future__ import annotations

import io

import numpy as np
from scipy.signal import spectrogram, welch

from backend.app.database.models import Artifact, Seizure
from backend.app.storage.base import Storage
from neuroconsensus.preprocessing.core import bipolar_reference, common_average_reference
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs


class WaveformRangeError(ValueError):
    """Requested waveform interval is outside the persisted bounded preview."""


def _load_preview(storage: Storage, artifact: Artifact) -> tuple[np.ndarray, list[str], float, float, float]:
    raw = storage.get_bytes(artifact.storage_key)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        data = np.asarray(z["data"], dtype=float)
        names = [str(x) for x in z["channel_names"].tolist()]
        sfreq = float(z["sfreq"][0])
        start_s = float(z["start_s"][0])
        ueo_s = float(z["ueo_s"][0])
    return data, names, sfreq, start_s, ueo_s


def _montage(data: np.ndarray, names: list[str], montage: str) -> tuple[np.ndarray, list[str]]:
    if montage == "referential":
        return data, names
    if montage == "car":
        return common_average_reference(data), names
    if montage == "bipolar":
        pairs = longitudinal_bipolar_pairs(names)
        if not pairs:
            raise ValueError("no valid bipolar pairs in preview")
        index = {name: i for i, name in enumerate(names)}
        return bipolar_reference(data, [(index[a], index[b]) for _, a, b in pairs]), [x[0] for x in pairs]
    raise ValueError("montage must be referential, bipolar, or car")


def bounded_waveform(
    storage: Storage,
    artifact: Artifact,
    seizure: Seizure,
    *,
    start_s: float | None,
    duration_s: float,
    requested_channels: list[str],
    montage: str,
    max_channels: int = 16,
) -> dict:
    data, names, sfreq, preview_start, ueo_s = _load_preview(storage, artifact)
    data, names = _montage(data, names, montage)
    if requested_channels:
        unknown = [x for x in requested_channels if x not in names]
        if unknown:
            raise ValueError(f"unknown channels: {unknown[:5]}")
        selected = requested_channels[:max_channels]
    else:
        selected = names[:max_channels]
    idx = [names.index(x) for x in selected]
    query_start = (ueo_s - 5.0) if start_s is None else float(start_s)
    preview_end = preview_start + data.shape[-1] / sfreq
    query_end = query_start + duration_s
    if query_start < preview_start - 1e-9 or query_end > preview_end + 1e-9:
        raise WaveformRangeError(
            f"requested range {query_start:.3f}-{query_end:.3f}s lies outside generated preview "
            f"{preview_start:.3f}-{preview_end:.3f}s"
        )
    a = int(round((query_start - preview_start) * sfreq))
    b = min(data.shape[-1], a + int(round(duration_s * sfreq)))
    segment = data[idx, a:b]
    times = query_start + np.arange(segment.shape[-1]) / sfreq
    return {
        "seizure_id": seizure.id,
        "start_s": query_start,
        "duration_s": segment.shape[-1] / sfreq,
        "sfreq": sfreq,
        "montage": montage,
        "channels": selected,
        "times_s": times.tolist(),
        "samples": segment.tolist(),
        "ueo_s": ueo_s,
        "analysis_windows": {
            "baseline": [ueo_s - 60.0, ueo_s - 10.0],
            "onset": [ueo_s, ueo_s + 1.0],
            "early_spread": [ueo_s + 1.0, ueo_s + 10.0],
        },
        "status": "ok",
    }


def spectra_from_waveform(waveform: dict) -> dict:
    data = np.asarray(waveform["samples"], dtype=float)
    sfreq = float(waveform["sfreq"])
    psd_rows = []
    for name, row in zip(waveform["channels"], data, strict=True):
        nperseg = min(len(row), max(32, int(round(sfreq * 2))))
        f, p = welch(row, fs=sfreq, nperseg=nperseg)
        keep = f <= min(100.0, sfreq / 2)
        psd_rows.append({"channel": name, "frequencies_hz": f[keep].tolist(), "power": p[keep].tolist()})
    spectro = None
    if data.size:
        row = data[0]
        nperseg = min(len(row), max(32, int(round(sfreq))))
        if nperseg >= 16:
            f, t, sxx = spectrogram(row, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2)
            keep = f <= min(100.0, sfreq / 2)
            spectro = {
                "channel": waveform["channels"][0],
                "frequencies_hz": f[keep].tolist(),
                "times_s": (np.asarray(t) + float(waveform["start_s"])).tolist(),
                "power": sxx[keep].tolist(),
            }
    return {"psd": psd_rows, "spectrogram": spectro}
