from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


class ReferenceAgreementError(ValueError):
    """Raised when the authors' shipped reference derivative cannot be interpreted safely."""


def _binary_mask(value: Any, *, field: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ReferenceAgreementError(f"{field} must be a one-dimensional channel mask")
    if arr.dtype == bool:
        return arr.astype(int)
    try:
        numeric = arr.astype(int)
    except (TypeError, ValueError) as exc:
        raise ReferenceAgreementError(f"{field} contains non-binary values") from exc
    if not np.isin(numeric, [0, 1]).all():
        raise ReferenceAgreementError(f"{field} contains non-binary values")
    return numeric


def _finite_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def reproduce_authors_reference_pickle(pickle_path: Path, *, center: str = "HUP") -> dict[str, Any]:
    """Reproduce the authors' shipped-derivative reliability calculation.

    This is deliberately *reference-only*. The public ``scientific_data`` branch currently describes
    78 seizures / 29 patients, whereas the frozen NeuroConsensus confirmatory target is Pennsieve 530
    Version 1 with 83 seizures / 32 patients. Therefore a successful result here may cross-check the
    implementation/method, but it can never satisfy the frozen Version-1 source-validation gate.
    """
    path = Path(pickle_path)
    if not path.is_file():
        raise ReferenceAgreementError(f"reference pickle does not exist: {path}")
    frame = pd.read_pickle(path)
    required = {"patient", "ueo", "sec", "ueo_consensus", "sec_consensus"}
    missing = required - set(frame.columns)
    if missing:
        raise ReferenceAgreementError(f"reference pickle missing columns: {sorted(missing)}")

    eligible = frame[frame["ueo"].apply(lambda x: isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 3)].copy()
    total_seizures = int(eligible["Seizure_ID"].nunique()) if "Seizure_ID" in eligible else int(len(eligible))
    total_patients = int(eligible["patient"].astype(str).nunique())

    center_upper = center.upper().strip()
    if center_upper:
        scoped = eligible[eligible["patient"].astype(str).str.upper().str.startswith(center_upper)].copy()
    else:
        scoped = eligible
    if scoped.empty:
        raise ReferenceAgreementError(f"no eligible rows for center scope {center!r}")

    rows: list[dict[str, Any]] = []
    for idx, row in scoped.iterrows():
        seizure_id = str(row["Seizure_ID"]) if "Seizure_ID" in scoped else str(idx)
        for note, consensus_col in (("ueo", "ueo_consensus"), ("sec", "sec_consensus")):
            annotations = list(row[note])
            consensus = _binary_mask(row[consensus_col], field=consensus_col)
            masks = [_binary_mask(a, field=note) for a in annotations]
            if any(len(m) != len(consensus) for m in masks):
                raise ReferenceAgreementError(f"channel-universe length mismatch for {seizure_id}/{note}")
            pairwise = [float(cohen_kappa_score(masks[a], masks[b])) for a, b in combinations(range(len(masks)), 2)]
            vs_consensus = [float(cohen_kappa_score(mask, consensus)) for mask in masks]
            rows.append(
                {
                    "patient": str(row["patient"]),
                    "seizure_id": seizure_id,
                    "note": "Onset" if note == "ueo" else "Spread",
                    "pairwise_kappa": _finite_mean(pairwise),
                    "consensus_kappa": _finite_mean(vs_consensus),
                    "annotators": len(masks),
                    "channels": len(consensus),
                }
            )

    result = pd.DataFrame(rows)
    summary: dict[str, dict[str, float | int]] = {}
    for note, group in result.groupby("note", sort=True):
        summary[str(note)] = {
            "seizures": int(group["seizure_id"].nunique()),
            "patients": int(group["patient"].nunique()),
            "mean_pairwise_kappa": _finite_mean(group["pairwise_kappa"].tolist()),
            "mean_consensus_kappa": _finite_mean(group["consensus_kappa"].tolist()),
        }

    return {
        "status": "REFERENCE_ONLY",
        "automatic_frozen_v1_gate": False,
        "reference_artifact": str(path.resolve()),
        "reference_branch_declared_cohort": {"seizures": total_seizures, "patients": total_patients},
        "scope": center_upper or "ALL",
        "method": "per-seizure mean unique-pair Cohen kappa and annotator-vs-consensus Cohen kappa from shipped binary channel masks",
        "summary": summary,
        "rows": rows,
        "warning": (
            "This processed derivative belongs to the public scientific_data branch cohort and must not be used "
            "to satisfy the Pennsieve-530 Version-1 83-seizure/32-patient confirmatory source-validation gate."
        ),
    }


def write_reference_agreement_report(result: dict[str, Any], output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
