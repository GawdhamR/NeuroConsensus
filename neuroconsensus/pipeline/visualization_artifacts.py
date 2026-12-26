from __future__ import annotations

import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from neuroconsensus.io.annotation_contract import ExpertDecision, load_annotation_contract
from neuroconsensus.io.mne_loader import load_recording


@dataclass(frozen=True)
class WaveformPreview:
    patient_id: str
    seizure_id: str
    seizure_type: str
    recording: str
    ueo_s: float
    start_s: float
    end_s: float
    sfreq: float
    channel_names: tuple[str, ...]
    npz_bytes: bytes


def _groups(root: Path) -> dict[tuple[str, str], list[ExpertDecision]]:
    result: dict[tuple[str, str], list[ExpertDecision]] = defaultdict(list)
    for row in load_annotation_contract(root):
        result[(row.patient_id, row.seizure_id)].append(row)
    return result


def build_waveform_previews(
    root: str | Path,
    *,
    pre_ueo_s: float = 5.0,
    post_ueo_s: float = 15.0,
    max_sfreq: float = 256.0,
) -> list[WaveformPreview]:
    """Build bounded referential preview artifacts; never serializes full recordings."""
    root = Path(root)
    previews: list[WaveformPreview] = []
    for (patient_id, seizure_id), decisions in sorted(_groups(root).items()):
        recordings = {d.recording for d in decisions}
        ueo_values = {d.consensus_ueo_s for d in decisions}
        if len(recordings) != 1 or len(ueo_values) != 1:
            continue
        recording = next(iter(recordings))
        ueo_s = float(next(iter(ueo_values)))
        raw = load_recording(root / recording, preload=True)
        sfreq = float(raw.info["sfreq"])
        start_s = max(0.0, ueo_s - pre_ueo_s)
        end_s = min(float(raw.n_times / sfreq), ueo_s + post_ueo_s)
        start = int(round(start_s * sfreq))
        stop = int(round(end_s * sfreq))
        if stop <= start:
            continue
        good = [i for i, name in enumerate(raw.ch_names) if name not in raw.info.get("bads", [])]
        if not good:
            continue
        data = raw.get_data(picks=good, start=start, stop=stop).astype(np.float64, copy=False)
        names = [raw.ch_names[i] for i in good]
        out_sfreq = sfreq
        if sfreq > max_sfreq:
            # Integer-rate recordings are expected here; rational resampling preserves anti-aliasing.
            from fractions import Fraction

            frac = Fraction(max_sfreq / sfreq).limit_denominator(1000)
            data = resample_poly(data, frac.numerator, frac.denominator, axis=-1)
            out_sfreq = sfreq * frac.numerator / frac.denominator
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            data=data.astype(np.float32),
            channel_names=np.asarray(names, dtype="U128"),
            sfreq=np.asarray([out_sfreq], dtype=np.float64),
            start_s=np.asarray([start_s], dtype=np.float64),
            ueo_s=np.asarray([ueo_s], dtype=np.float64),
        )
        previews.append(
            WaveformPreview(
                patient_id=patient_id,
                seizure_id=seizure_id,
                seizure_type=decisions[0].seizure_type or "unknown",
                recording=recording,
                ueo_s=ueo_s,
                start_s=start_s,
                end_s=start_s + data.shape[-1] / out_sfreq,
                sfreq=out_sfreq,
                channel_names=tuple(names),
                npz_bytes=buf.getvalue(),
            )
        )
    return previews
