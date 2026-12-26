from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VoteLabels:
    positive_votes: int
    n_annotators: int
    soft: float
    majority: bool
    entropy_bits: float


def binary_entropy(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if p in (0.0, 1.0):
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def derive_vote_labels(positive_votes: int, n_annotators: int) -> VoteLabels:
    if n_annotators <= 0:
        raise ValueError("n_annotators must be positive")
    if positive_votes < 0 or positive_votes > n_annotators:
        raise ValueError("positive_votes must be between 0 and n_annotators")
    soft = positive_votes / n_annotators
    # Strict majority. An even-number tie remains negative/undecided under the binary field;
    # the exact vote fraction and entropy preserve the tie rather than hiding it.
    majority = positive_votes > n_annotators / 2
    return VoteLabels(positive_votes, n_annotators, soft, majority, binary_entropy(soft))
