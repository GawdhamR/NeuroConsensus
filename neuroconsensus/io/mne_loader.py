from __future__ import annotations

from pathlib import Path

import mne


def load_recording(path: str | Path, *, preload: bool = False) -> mne.io.BaseRaw:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".edf", ".bdf"}:
        try:
            return mne.io.read_raw_edf(p, preload=preload, verbose="ERROR")
        except Exception as exc:
            # Some source EDF+ annotation text is Latin-1. This changes only
            # annotation text decoding, not digital signal samples or scaling.
            if "invalid byte in at least one annotations channel" not in str(exc):
                raise
            return mne.io.read_raw_edf(p, preload=preload, encoding="latin1", verbose="ERROR")
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(p, preload=preload, verbose="ERROR")
    if suffix == ".set":
        return mne.io.read_raw_eeglab(p, preload=preload, verbose="ERROR")
    raise ValueError(f"unsupported recording format: {suffix}")


def load_bids_recording(*, root: str | Path, subject: str, task: str | None = None, run: str | None = None, session: str | None = None, suffix: str = "ieeg", extension: str | None = None, preload: bool = False) -> mne.io.BaseRaw:
    try:
        from mne_bids import BIDSPath, read_raw_bids
    except ImportError as exc:
        raise RuntimeError("mne-bids is required for BIDS loading") from exc
    bids_path = BIDSPath(root=root, subject=subject, task=task, run=run, session=session, suffix=suffix, extension=extension, datatype="ieeg")
    return read_raw_bids(bids_path, verbose=False, extra_params={"preload": preload})
