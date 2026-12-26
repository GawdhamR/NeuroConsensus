from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Iterable, Literal

from neuroconsensus.labels.core import VoteLabels, derive_vote_labels


@dataclass(frozen=True)
class RaterObservation:
    patient_id: str
    seizure_id: str
    channel_name: str
    annotator_code: str
    onset: bool | None
    spread: bool | None
    ueo_s: float | None = None


@dataclass(frozen=True)
class AggregatedChannelVotes:
    patient_id: str
    seizure_id: str
    channel_name: str
    onset: VoteLabels | None
    spread: VoteLabels | None
    missing_onset_decisions: int
    missing_spread_decisions: int
    observed_annotators: tuple[str, ...]


def _aggregate_target(values: list[bool | None]) -> tuple[VoteLabels | None, int]:
    observed = [x for x in values if x is not None]
    missing = len(values) - len(observed)
    if not observed:
        return None, missing
    positive = sum(bool(x) for x in observed)
    return derive_vote_labels(positive, len(observed)), missing


def aggregate_rater_observations(rows: Iterable[RaterObservation]) -> list[AggregatedChannelVotes]:
    grouped: dict[tuple[str, str, str], list[RaterObservation]] = defaultdict(list)
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        identity = (row.patient_id, row.seizure_id, row.channel_name, row.annotator_code)
        if identity in seen:
            raise ValueError(f"duplicate rater observation: {identity}")
        seen.add(identity)
        grouped[identity[:3]].append(row)
    output: list[AggregatedChannelVotes] = []
    for key, group in sorted(grouped.items()):
        onset, missing_onset = _aggregate_target([x.onset for x in group])
        spread, missing_spread = _aggregate_target([x.spread for x in group])
        output.append(
            AggregatedChannelVotes(
                key[0], key[1], key[2], onset, spread, missing_onset, missing_spread,
                tuple(sorted(x.annotator_code for x in group)),
            )
        )
    return output


def consensus_ueo(rows: Iterable[RaterObservation]) -> float | None:
    values = [float(x.ueo_s) for x in rows if x.ueo_s is not None]
    return float(median(values)) if values else None
