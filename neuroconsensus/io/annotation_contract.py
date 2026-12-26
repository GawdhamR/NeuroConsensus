from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExpertDecision:
    patient_id: str
    seizure_id: str
    recording: str
    annotator_code: str
    consensus_ueo_s: float
    spread_time_s: float | None
    channel_name: str
    onset: bool | None
    spread: bool | None
    seizure_type: str | None
    spread_window_end_s: float | None = None
    annotation_unit: str | None = None


REQUIRED_COLUMNS = {
    "patient_id", "seizure_id", "recording", "annotator_code", "consensus_ueo_s",
    "channel_name", "onset", "spread",
}


def _optional_bool(value: str | None) -> bool | None:
    v = (value or "").strip().lower()
    if not v or v in {"na", "n/a", "null", "none", "."}:
        return None
    if v in {"1", "true", "yes"}:
        return True
    if v in {"0", "false", "no"}:
        return False
    raise ValueError(f"invalid boolean annotation value: {value!r}")


def load_annotation_contract(root: str | Path, *, annotation_path: str | Path | None = None) -> list[ExpertDecision]:
    path = Path(annotation_path) if annotation_path is not None else Path(root) / "neuroconsensus_annotations.tsv"
    if not path.exists():
        raise FileNotFoundError(
            "neuroconsensus_annotations.tsv is required for scientific extraction; "
            "dataset-specific importers must canonicalize source annotations to this contract"
        )
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"annotation contract missing columns: {sorted(missing)}")
        rows: list[ExpertDecision] = []
        seen: set[tuple[str, str, str, str]] = set()
        for line_no, r in enumerate(reader, start=2):
            key = (
                r["patient_id"].strip(),
                r["seizure_id"].strip(),
                r["channel_name"].strip(),
                r["annotator_code"].strip(),
            )
            if key in seen:
                raise ValueError(f"duplicate annotator decision at line {line_no}: {key}")
            seen.add(key)
            spread_time = (r.get("spread_time_s") or "").strip()
            spread_end = (r.get("spread_window_end_s") or "").strip()
            rows.append(
                ExpertDecision(
                    patient_id=key[0],
                    seizure_id=key[1],
                    recording=r["recording"].strip(),
                    annotator_code=key[3],
                    consensus_ueo_s=float(r["consensus_ueo_s"]),
                    spread_time_s=float(spread_time) if spread_time else None,
                    channel_name=key[2],
                    onset=_optional_bool(r.get("onset")),
                    spread=_optional_bool(r.get("spread")),
                    seizure_type=(r.get("seizure_type") or "").strip() or None,
                    spread_window_end_s=float(spread_end) if spread_end else None,
                    annotation_unit=(r.get("annotation_unit") or "").strip() or None,
                )
            )
    if not rows:
        raise ValueError("annotation contract is empty")
    return rows
