from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score


class SourceValidationError(ValueError):
    pass


@dataclass(frozen=True)
class AgreementTarget:
    expected: float
    tolerance: float


@dataclass(frozen=True)
class AgreementProtocol:
    required_seizures: int
    required_scope: str
    onset_interrater: AgreementTarget
    spread_interrater: AgreementTarget
    onset_consensus: AgreementTarget
    spread_consensus: AgreementTarget


def load_protocol(path: Path) -> AgreementProtocol:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AgreementProtocol(
        required_seizures=int(raw["required_seizures"]),
        required_scope=str(raw["required_scope"]),
        onset_interrater=AgreementTarget(**raw["targets"]["onset_interrater"]),
        spread_interrater=AgreementTarget(**raw["targets"]["spread_interrater"]),
        onset_consensus=AgreementTarget(**raw["targets"]["onset_consensus"]),
        spread_consensus=AgreementTarget(**raw["targets"]["spread_consensus"]),
    )


def _strict_bool(series: pd.Series, *, column: str) -> np.ndarray:
    if series.isna().any():
        raise SourceValidationError(
            f"{column} contains missing expert decisions. Dataset 530 source validation requires the "
            "explicit valid-channel universe; missing visibility cannot be silently treated as negative."
        )
    values = series.astype(int).to_numpy()
    if not np.isin(values, [0, 1]).all():
        raise SourceValidationError(f"{column} contains non-binary values")
    return values


def _mean_or_nan(values: list[float]) -> float:
    a = np.asarray(values, dtype=float)
    return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")


def _seizure_agreement(group: pd.DataFrame, target: str) -> tuple[float, float]:
    annotators = sorted(group["annotator_code"].astype(str).unique())
    if len(annotators) < 3:
        raise SourceValidationError("source-validation seizure has fewer than three observed experts")
    channels = sorted(group["channel_name"].astype(str).unique())
    pivot = group.pivot(index="channel_name", columns="annotator_code", values=target).reindex(index=channels, columns=annotators)
    if pivot.isna().any().any():
        missing = int(pivot.isna().sum().sum())
        raise SourceValidationError(
            f"{missing} expert/channel decisions are absent for {target}; the negative-channel universe is unresolved"
        )
    votes = pivot.astype(int)
    n = votes.shape[1]
    consensus = (votes.sum(axis=1).to_numpy() > n / 2).astype(int)
    pairwise = [float(cohen_kappa_score(votes[a].to_numpy(), votes[b].to_numpy())) for a, b in combinations(annotators, 2)]
    with_consensus = [float(cohen_kappa_score(votes[a].to_numpy(), consensus)) for a in annotators]
    return _mean_or_nan(pairwise), _mean_or_nan(with_consensus)


def reproduce_dataset530_agreement(annotation_tsv: Path, protocol_path: Path) -> dict:
    """Reproduce the source paper's channel-level reliability calculation from canonical decisions.

    The source paper computes Cohen's kappa per seizure, averages all annotator-pair kappas for
    inter-rater agreement and all annotator-vs-majority-consensus kappas for consensus agreement,
    then summarizes seizures. Dataset 530's primary technical-validation analysis is scoped to the
    adult epilepsy center; the canonicalizer must mark that scope explicitly rather than inferring it.
    """
    protocol = load_protocol(protocol_path)
    frame = pd.read_csv(annotation_tsv, sep="\t")
    required = {"patient_id", "seizure_id", "channel_name", "annotator_code", "onset", "spread", "validation_cohort"}
    missing = required - set(frame.columns)
    if missing:
        raise SourceValidationError(f"canonical annotation table missing source-validation fields: {sorted(missing)}")
    scoped = frame[frame["validation_cohort"].astype(str) == protocol.required_scope].copy()
    seizures = scoped[["patient_id", "seizure_id"]].drop_duplicates()
    if len(seizures) != protocol.required_seizures:
        raise SourceValidationError(
            f"source-validation scope has {len(seizures)} seizures; expected {protocol.required_seizures}. "
            "Do not relax the cohort or substitute pediatric seizures to make the gate pass."
        )
    rows: list[dict] = []
    for (patient_id, seizure_id), group in scoped.groupby(["patient_id", "seizure_id"], sort=True):
        # Force strict binary/missing validation before kappa.
        _strict_bool(group["onset"], column="onset")
        _strict_bool(group["spread"], column="spread")
        onset_inter, onset_cons = _seizure_agreement(group, "onset")
        spread_inter, spread_cons = _seizure_agreement(group, "spread")
        rows.append({
            "patient_id": str(patient_id), "seizure_id": str(seizure_id),
            "seizure_type": str(group["seizure_type"].iloc[0]) if "seizure_type" in group else "unknown",
            "onset_interrater": onset_inter, "onset_consensus": onset_cons,
            "spread_interrater": spread_inter, "spread_consensus": spread_cons,
        })
    result_frame = pd.DataFrame(rows)
    observed = {name: _mean_or_nan(result_frame[name].tolist()) for name in (
        "onset_interrater", "spread_interrater", "onset_consensus", "spread_consensus"
    )}
    targets = {
        "onset_interrater": protocol.onset_interrater,
        "spread_interrater": protocol.spread_interrater,
        "onset_consensus": protocol.onset_consensus,
        "spread_consensus": protocol.spread_consensus,
    }
    comparisons = {
        key: {
            "observed": observed[key], "expected": target.expected, "tolerance": target.tolerance,
            "absolute_error": abs(observed[key] - target.expected),
            "passed": bool(np.isfinite(observed[key]) and abs(observed[key] - target.expected) <= target.tolerance),
        }
        for key, target in targets.items()
    }
    subtype = {}
    if "seizure_type" in result_frame:
        for seizure_type, g in result_frame.groupby("seizure_type"):
            subtype[str(seizure_type)] = {
                c: _mean_or_nan(g[c].tolist()) for c in ("onset_interrater", "spread_interrater", "onset_consensus", "spread_consensus")
            }
    return {
        "passed": all(x["passed"] for x in comparisons.values()),
        "method": "per-seizure average pairwise Cohen kappa and annotator-vs-majority-consensus Cohen kappa",
        "scope": protocol.required_scope,
        "seizures": len(result_frame),
        "comparisons": comparisons,
        "seizure_type_summary": subtype,
        "rows": rows,
    }


def write_source_validation_report(result: dict, *, json_path: Path, html_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    comparisons = "".join(
        f"<tr><td>{name}</td><td>{d['observed']:.4f}</td><td>{d['expected']:.4f}</td><td>{d['tolerance']:.4f}</td><td>{'PASS' if d['passed'] else 'FAIL'}</td></tr>"
        for name, d in result["comparisons"].items()
    )
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Pennsieve 530 source validation</title></head><body>
<h1>Pennsieve 530 source technical-validation reproduction</h1>
<p><strong>Gate:</strong> {'PASS' if result['passed'] else 'FAIL'}</p>
<p>Scope: {result['scope']} | seizures: {result['seizures']}</p>
<p>Method: {result['method']}</p>
<table border='1'><thead><tr><th>Metric</th><th>Observed</th><th>Published target</th><th>Frozen tolerance</th><th>Status</th></tr></thead><tbody>{comparisons}</tbody></table>
<p>Failure blocks primary confirmatory model training. This report does not establish biological ground truth.</p>
</body></html>"""
    html_path.write_text(html, encoding="utf-8")
