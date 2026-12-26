from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroconsensus.preprocessing.core import extract_window


@dataclass(frozen=True)
class AnalysisWindows:
    baseline: np.ndarray
    immediate_preonset: np.ndarray
    onset: np.ndarray
    spread: np.ndarray
    later_ictal: np.ndarray | None


def segment_analysis_windows(
    data: np.ndarray,
    sfreq: float,
    event_sample: int,
    *,
    baseline: tuple[float, float] = (-60.0, -10.0),
    immediate_preonset: tuple[float, float] = (-1.0, 0.0),
    onset: tuple[float, float] = (0.0, 1.0),
    spread: tuple[float, float] = (1.0, 10.0),
    later_ictal: tuple[float, float] | None = (10.0, 20.0),
) -> AnalysisWindows:
    return AnalysisWindows(
        baseline=extract_window(data, sfreq, event_sample, *baseline),
        immediate_preonset=extract_window(data, sfreq, event_sample, *immediate_preonset),
        onset=extract_window(data, sfreq, event_sample, *onset),
        spread=extract_window(data, sfreq, event_sample, *spread),
        later_ictal=None if later_ictal is None else extract_window(data, sfreq, event_sample, *later_ictal),
    )
