from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import typer
import yaml
from rich import print

from neuroconsensus import __version__
from neuroconsensus.io.bids_audit import audit_bids, write_audit
from neuroconsensus.pipeline.extract_bids import extract_bids_feature_table
from neuroconsensus.pipeline.inference_bids import extract_bids_inference_feature_table
from neuroconsensus.pipeline.modeling import prediction_diagnostics, train_study_model
from neuroconsensus.evaluation.ablation import primary_hard_vs_soft_comparison, primary_hard_vs_soft_with_predictions, run_model_ablation_matrix
from neuroconsensus.evaluation.sensitivity import run_preprocessing_sensitivity
from neuroconsensus.evaluation.uncertainty_study import patient_exclusive_uncertainty
from neuroconsensus.reporting.exports import reproducible_html_report, rows_to_safe_csv
from neuroconsensus.reporting.receipt import artifact_hashes, runtime_environment, sha256_file, stable_config_hash

app = typer.Typer(help="NeuroConsensus research platform CLI", no_args_is_help=True)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _read_config(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise typer.BadParameter("configuration does not exist or is empty")
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise typer.BadParameter(f"configuration parse failed: {exc}") from exc
    if not isinstance(data, dict):
        raise typer.BadParameter("top-level configuration must be an object/mapping")
    return data


def _prediction_digest(values) -> str:
    raw = "\n".join(f"{float(x):.12g}" for x in values).encode()
    return hashlib.sha256(raw).hexdigest()


def _dataset_evidence(dataset_key: str, manifest_path: Path, provenance_path: Path | None = None) -> dict:
    from neuroconsensus.data_sources.manifests import read_manifest
    from neuroconsensus.data_sources.registry import load_registry

    if not manifest_path.exists():
        raise typer.BadParameter(f"dataset manifest is required for a real-data receipt: {manifest_path}")
    manifest = read_manifest(manifest_path)
    entry = load_registry().get(dataset_key)
    if manifest.source_identifier != dataset_key or manifest.source_version != entry.pinned_version:
        raise typer.BadParameter(
            f"dataset manifest does not match frozen source: expected {dataset_key} v{entry.pinned_version}, "
            f"observed {manifest.source_identifier} v{manifest.source_version}"
        )
    evidence = {
        "dataset_key": dataset_key,
        "dataset_fingerprint": manifest.fingerprint(),
        "dataset_version": entry.pinned_version,
        "source_doi": entry.doi,
        "license": entry.license,
        "manifest_sha256": sha256_file(manifest_path),
    }
    if provenance_path is not None:
        if not provenance_path.exists():
            raise typer.BadParameter(f"dataset provenance is required for a real-data receipt: {provenance_path}")
        evidence["provenance_sha256"] = sha256_file(provenance_path)
    return evidence


@app.command()
def version() -> None:
    print(__version__)


@app.command("audit-dataset")
def audit_dataset(
    bids_root: Path,
    output_dir: Path = Path("outputs/audit"),
    deep_hash: bool = False,
    inspect_recordings: bool = True,
) -> None:
    """Audit BIDS structure, annotations, signals and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result = audit_bids(bids_root, deep_hash=deep_hash, inspect_recordings=inspect_recordings)
    write_audit(result, output_dir / "audit.json", output_dir / "audit.html")
    print(json.dumps(result.to_dict(), indent=2))
    if not result.passed:
        raise typer.Exit(2)


@app.command("extract-features")
def extract_features(
    bids_root: Path,
    output: Path = Path("outputs/features.csv"),
    summary_output: Path = Path("outputs/features-summary.json"),
    annotation_tsv: Path | None = typer.Option(
        None, "--annotation-tsv",
        help="Canonical derived annotation contract. Raw source data remain immutable.",
    ),
) -> None:
    """Run the MNE/BIDS preprocessing and interpretable feature pipeline."""
    frame, summary = extract_bids_feature_table(bids_root, annotation_path=annotation_tsv)
    _write_bytes(output, rows_to_safe_csv(frame.to_dict(orient="records")))
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary.__dict__, indent=2, sort_keys=True), encoding="utf-8")
    print({"rows": len(frame), "output": str(output), "summary": str(summary_output)})


@app.command("extract-inference-features")
def extract_inference_features(
    bids_root: Path,
    output: Path = Path("outputs/inference-features.csv"),
    summary_output: Path = Path("outputs/inference-features-summary.json"),
) -> None:
    """Extract label-free features from explicit BIDS seizure events for a validated model."""
    frame, summary = extract_bids_inference_feature_table(bids_root)
    _write_bytes(output, rows_to_safe_csv(frame.to_dict(orient="records")))
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary.__dict__, indent=2, sort_keys=True), encoding="utf-8")
    print({
        "rows": len(frame),
        "output": str(output),
        "summary": str(summary_output),
        "labels_used": False,
        "purpose": "prediction-only with a previously validated compatible model",
    })


@app.command("extract-external-ictal-features")
def extract_external_ictal_features(
    bids_root: Path,
    dataset_key: str = typer.Option(..., "--dataset"),
    output: Path = Path("outputs/external-ictal-features.csv"),
    summary_output: Path = Path("outputs/external-ictal-features-summary.json"),
    soz_column: str | None = typer.Option(None, "--soz-column"),
) -> None:
    """Extract UEO-dependent features and attach patient-level clinical SOZ labels explicitly."""
    from neuroconsensus.data_sources.clinical_labels import attach_patient_soz_labels
    from neuroconsensus.data_sources.compatibility import require_model_profile_compatibility
    require_model_profile_compatibility(dataset_key, "NC-ONSET-CROSSCOHORT-CORE")
    frame, extraction = extract_bids_inference_feature_table(bids_root)
    labeled, mapping = attach_patient_soz_labels(frame, bids_root, soz_column=soz_column)
    _write_bytes(output, rows_to_safe_csv(labeled.to_dict(orient="records")))
    payload = {
        "dataset_key": dataset_key,
        "extraction": extraction.__dict__,
        "clinical_mapping": mapping.__dict__,
        "label_semantics": "patient-level clinical SOZ consensus; not independent expert votes",
        "compatibility": "APPROXIMATE_SOZ_COMPATIBLE",
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"rows": len(labeled), "output": str(output), "summary": str(summary_output)})


@app.command("extract-interictal-features")
def extract_interictal_features(
    bids_root: Path,
    dataset_key: str = typer.Option(..., "--dataset"),
    output: Path = Path("outputs/interictal-soz-features.csv"),
    summary_output: Path = Path("outputs/interictal-soz-features-summary.json"),
    soz_column: str | None = typer.Option(None, "--soz-column"),
    window_seconds: float = typer.Option(60.0, "--window-seconds"),
) -> None:
    """Extract the dedicated interictal representation; never invent an ictal UEO."""
    from neuroconsensus.data_sources.clinical_labels import attach_patient_soz_labels
    from neuroconsensus.data_sources.compatibility import require_model_profile_compatibility
    from neuroconsensus.pipeline.interictal_bids import extract_interictal_soz_feature_table
    require_model_profile_compatibility(dataset_key, "NC-INTERICTAL-SOZ")
    frame, extraction = extract_interictal_soz_feature_table(bids_root, window_seconds=window_seconds)
    labeled, mapping = attach_patient_soz_labels(frame, bids_root, soz_column=soz_column)
    _write_bytes(output, rows_to_safe_csv(labeled.to_dict(orient="records")))
    payload = {
        "dataset_key": dataset_key,
        "extraction": extraction.__dict__,
        "clinical_mapping": mapping.__dict__,
        "model_profile": "NC-INTERICTAL-SOZ",
        "ictal_ueo_used": False,
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"rows": len(labeled), "output": str(output), "summary": str(summary_output)})


@app.command("train-model")
def train_model(
    feature_table: Path,
    cohort_report: Path = typer.Option(..., "--cohort-report", help="Passing complete-cohort preflight report"),
    model_output: Path = Path("outputs/model.joblib"),
    metrics_output: Path = Path("outputs/model-metrics.json"),
    receipt_output: Path = Path("outputs/analysis-receipt.json"),
    target: Literal["onset", "spread"] = "onset",
    label_mode: Literal["majority", "soft"] = "soft",
    algorithm: Literal["elastic_net", "boosted_tree"] = "elastic_net",
    feature_mode: Literal["signal", "signal_geometry", "signal_connectivity", "signal_geometry_connectivity"] = "signal",
    seed: int = 43,
) -> None:
    """Fit a patient-exclusive evaluated model and persist an immutable local artifact."""
    if not cohort_report.exists():
        raise typer.BadParameter("complete-cohort preflight is required before training")
    gate = json.loads(cohort_report.read_text(encoding="utf-8"))
    if gate.get("passed") is not True or gate.get("hard_gate_failures"):
        raise typer.BadParameter("complete-cohort preflight hard gates did not pass")
    if gate.get("annotation_unit") != "bipolar" or gate.get("expert_denominator_status") != "explicit bipolar decisions":
        raise typer.BadParameter("primary bipolar target requires verified per-channel expert decisions")
    frame = pd.read_csv(feature_table)
    if not set(frame["patient_id"].astype(str).str.removeprefix("sub-")) <= {
        str(row["patient_id"]).removeprefix("sub-") for row in gate.get("recordings", [])
    }:
        raise typer.BadParameter("feature-table patients are absent from the passing cohort preflight")
    model = train_study_model(frame, target=target, label_mode=label_mode, algorithm=algorithm, feature_mode=feature_mode)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_output)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(model.metrics, indent=2, sort_keys=True), encoding="utf-8")
    receipt = {
        "receipt_version": 1,
        "operation": "train-model",
        "dataset_fingerprint": sha256_file(feature_table),
        "feature_table": str(feature_table.resolve()),
        "config_sha256": stable_config_hash(
            {"target": target, "label_mode": label_mode, "algorithm": algorithm, "feature_mode": feature_mode}
        ),
        "model_version": __version__,
        "code_version": __version__,
        "seed": seed,
        "feature_schema": model.feature_schema_hash,
        "target": target,
        "label_mode": label_mode,
        "algorithm": algorithm,
        "feature_mode": feature_mode,
        "outer_prediction_sha256": _prediction_digest(model.outer_probability),
        "model_artifact_sha256": sha256_file(model_output),
    }
    receipt_output.parent.mkdir(parents=True, exist_ok=True)
    receipt_output.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print(
        {
            "model": str(model_output),
            "metrics": model.metrics,
            "receipt": str(receipt_output),
            "evidence_boundary": "Evaluation is patient-exclusive; results are scientific only for authorized real-data runs.",
        }
    )


@app.command("validate")
def validate(
    feature_table: Path,
    output_dir: Path = Path("outputs/validation"),
    target: Literal["onset", "spread"] = "onset",
    label_mode: Literal["majority", "soft"] = "soft",
    algorithm: Literal["elastic_net", "boosted_tree"] = "elastic_net",
) -> None:
    """Generate outer-fold predictions and validation metrics without persisting a final model."""
    frame = pd.read_csv(feature_table)
    model = train_study_model(frame, target=target, label_mode=label_mode, algorithm=algorithm)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = frame[["patient_id", "seizure_id", "electrode_id", f"{target}_votes", f"n_{target}_annotators"]].copy()
    out["outer_raw_probability"] = model.outer_raw_probability
    out["outer_calibrated_probability"] = model.outer_probability
    _write_bytes(output_dir / "outer_predictions.csv", rows_to_safe_csv(out.to_dict(orient="records")))
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {**model.metrics, "calibration_methods": model.calibration_methods},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print({"metrics": model.metrics, "output_dir": str(output_dir)})


@app.command("primary-comparison")
def primary_comparison(
    feature_table: Path,
    output: Path = Path("outputs/primary-comparison.json"),
    target: Literal["onset", "spread"] = "onset",
    bootstrap_replicates: int = 2000,
) -> None:
    """Run the paired hard-vs-soft elastic-net comparison on identical outer folds."""
    frame = pd.read_csv(feature_table)
    result = primary_hard_vs_soft_comparison(frame, target=target, n_boot=bootstrap_replicates)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print({"output": str(output), "confirmatory_success": result["confirmatory_success"]})


@app.command("ablation-study")
def ablation_study(
    feature_table: Path,
    output: Path = Path("outputs/ablation.csv"),
    target: Literal["onset", "spread"] = "onset",
) -> None:
    """Compare hard/soft, linear/nonlinear, signal/geometry/connectivity variants."""
    frame = pd.read_csv(feature_table)
    table = run_model_ablation_matrix(frame, target=target)
    _write_bytes(output, rows_to_safe_csv(table.to_dict(orient="records")))
    print({"output": str(output), "rows": len(table), "non_estimable": int((table["status"]!="estimable").sum())})


@app.command("sensitivity-study")
def sensitivity_study(
    bids_root: Path,
    output_dir: Path = Path("outputs/sensitivity"),
    target: Literal["onset", "spread"] = "onset",
    annotation_tsv: Path | None = typer.Option(
        None, "--annotation-tsv",
        help="Canonical derived annotation contract. Raw source data remain immutable.",
    ),
) -> None:
    """Re-run prespecified preprocessing variants and quantify methodological instability."""
    table, summary = run_preprocessing_sensitivity(
        bids_root, target=target, annotation_path=annotation_tsv
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_bytes(output_dir / "prediction-sensitivity.csv", rows_to_safe_csv(table.to_dict(orient="records")))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(summary)


@app.command("uncertainty-study")
def uncertainty_study(
    feature_table: Path,
    model_artifact: Path,
    output_dir: Path = Path("outputs/uncertainty"),
    bootstrap_members: int = 20,
) -> None:
    """Rebuild patient-exclusive uncertainty estimators and seizure-level risk/coverage curves."""
    frame = pd.read_csv(feature_table)
    model = joblib.load(model_artifact)
    result = patient_exclusive_uncertainty(frame, model, n_members=bootstrap_members)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_bytes(output_dir / "row-uncertainty.csv", rows_to_safe_csv(result["row_table"].to_dict(orient="records")))
    _write_bytes(output_dir / "seizure-uncertainty.csv", rows_to_safe_csv(result["seizure_table"].to_dict(orient="records")))
    summary = {k:v for k,v in result.items() if k not in {"row_table","seizure_table"}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print({"output_dir": str(output_dir), "risk_coverage_components": list(result["risk_coverage"])})


@app.command("predict")
def predict(
    model_artifact: Path,
    feature_table: Path,
    output: Path = Path("outputs/predictions.csv"),
) -> None:
    """Run compatible model inference on a derived feature table."""
    model = joblib.load(model_artifact)
    frame = pd.read_csv(feature_table)
    diagnostics = prediction_diagnostics(model, frame)
    cols = [c for c in ("patient_id", "seizure_id", "electrode_id") if c in frame]
    out = frame[cols].copy()
    out[f"{model.target}_consensus_probability"] = diagnostics.pop("probability")
    for column in diagnostics.columns:
        out[column] = diagnostics[column].values
    _write_bytes(output, rows_to_safe_csv(out.to_dict(orient="records")))
    print({
        "rows": len(out),
        "output": str(output),
        "target": model.target,
        "abstained_rows": int(out["abstained"].sum()),
        "estimand": "expert-consensus labeling under the modeled annotation protocol",
    })


@app.command("report")
def report(
    metrics: Path,
    output: Path = Path("outputs/report.html"),
    limitations: Path | None = None,
) -> None:
    """Generate a reproducible research-use HTML summary from machine-readable metrics."""
    summary = json.loads(metrics.read_text(encoding="utf-8"))
    if limitations:
        limitation_lines = [
            line.strip("- ")
            for line in limitations.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("-")
        ]
    else:
        limitation_lines = [
            "Expert consensus is not biological ground truth.",
            "Retrospective implanted-electrode data are subject to sampling bias.",
            "External and prospective validation are required before any clinical-use claim.",
            "The system must not recommend surgery or treatment.",
        ]
    _write_bytes(output, reproducible_html_report(summary, limitation_lines))
    print({"report": str(output), "metrics_sha256": sha256_file(metrics)})


@app.command("validate-config")
def validate_config(config: Path) -> None:
    data = _read_config(config)
    print(
        {
            "config": str(config),
            "sha256": sha256_file(config),
            "stable_semantic_hash": stable_config_hash(data),
        }
    )


@app.command("reproduce")
def reproduce(
    receipt: Path,
    output_dir: Path = Path("outputs/reproduction"),
    tolerance: float = 1e-12,
    feature_table_override: Path | None = typer.Option(None, "--feature-table-override"),
    raw_bids_root_override: Path | None = typer.Option(None, "--raw-bids-root-override"),
    annotation_tsv_override: Path | None = typer.Option(None, "--annotation-tsv-override"),
    regenerate_features: bool = typer.Option(True, "--regenerate-features/--reuse-features"),
) -> None:
    """Re-run a recorded local training analysis and verify its deterministic OOF digest."""
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if data.get("operation") == "r1-primary":
        required = {"feature_table", "feature_table_sha256", "bootstrap_replicates", "result_sha256"}
        missing = required - data.keys()
        if missing:
            raise typer.BadParameter(f"invalid R1 primary receipt, missing: {sorted(missing)}")
        feature_table = feature_table_override or Path(data["feature_table"])
        if regenerate_features and data.get("raw_bids_root") and data.get("canonical_annotation_tsv"):
            raw_root = raw_bids_root_override or Path(data["raw_bids_root"])
            annotation_tsv = annotation_tsv_override or Path(data["canonical_annotation_tsv"])
            if not raw_root.exists():
                raise typer.BadParameter(f"recorded raw BIDS root is unavailable: {raw_root}")
            if not annotation_tsv.exists():
                raise typer.BadParameter(f"recorded canonical annotation table is unavailable: {annotation_tsv}")
            expected_annotation_hash = data.get("canonical_annotation_sha256")
            if expected_annotation_hash and sha256_file(annotation_tsv) != expected_annotation_hash:
                raise typer.BadParameter("canonical annotation fingerprint does not match receipt")
            regenerated, summary = extract_bids_feature_table(raw_root, annotation_path=annotation_tsv)
            output_dir.mkdir(parents=True, exist_ok=True)
            regenerated_path = output_dir / "features.reproduced.csv"
            _write_bytes(regenerated_path, rows_to_safe_csv(regenerated.to_dict(orient="records")))
            (output_dir / "features-summary.reproduced.json").write_text(
                json.dumps(summary.__dict__, indent=2, sort_keys=True), encoding="utf-8"
            )
            if sha256_file(regenerated_path) != data["feature_table_sha256"]:
                raise typer.BadParameter(
                    "full-pipeline reproduction mismatch: regenerated feature-table fingerprint changed"
                )
            feature_table = regenerated_path
        if not feature_table.exists():
            raise typer.BadParameter(f"recorded feature table is unavailable: {feature_table}")
        if sha256_file(feature_table) != data["feature_table_sha256"]:
            raise typer.BadParameter("R1 primary feature-table fingerprint does not match receipt")
        frame = pd.read_csv(feature_table)
        result = primary_hard_vs_soft_comparison(
            frame, target="onset", n_boot=int(data["bootstrap_replicates"])
        )
        canonical = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()
        digest = hashlib.sha256(canonical).hexdigest()
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "primary-comparison.reproduced.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        matched = digest == data["result_sha256"]
        (output_dir / "reproduction.json").write_text(
            json.dumps({"matched": matched, "expected_result_sha256": data["result_sha256"], "observed_result_sha256": digest}, indent=2),
            encoding="utf-8",
        )
        if not matched:
            raise typer.BadParameter(
                "R1 primary reproduction mismatch; inspect primary-comparison.reproduced.json. "
                f"Numerical tolerance metadata was {tolerance:g}, but the canonical result digest changed."
            )
        print({"matched": True, "operation": "r1-primary", "output_dir": str(output_dir)})
        return

    required = {
        "dataset_fingerprint",
        "config_sha256",
        "model_version",
        "code_version",
        "seed",
        "feature_schema",
    }
    missing = required - data.keys()
    if missing:
        raise typer.BadParameter(f"invalid receipt, missing: {sorted(missing)}")
    if data.get("operation") != "train-model":
        raise typer.BadParameter("unsupported receipt operation")
    feature_table = feature_table_override or Path(data["feature_table"])
    if not feature_table.exists():
        raise typer.BadParameter(f"recorded feature table is unavailable: {feature_table}")
    if sha256_file(feature_table) != data["dataset_fingerprint"]:
        raise typer.BadParameter("recorded feature-table fingerprint does not match current input")
    frame = pd.read_csv(feature_table)
    model = train_study_model(
        frame,
        target=data["target"],
        label_mode=data["label_mode"],
        algorithm=data["algorithm"],
        feature_mode=data.get("feature_mode", "signal"),
    )
    digest = _prediction_digest(model.outer_probability)
    if digest != data.get("outer_prediction_sha256"):
        # Preserve a numerical diagnostic rather than pretending digest equivalence across library builds.
        output_dir.mkdir(parents=True, exist_ok=True)
        current = output_dir / "current_outer_predictions.csv"
        _write_bytes(current, rows_to_safe_csv([{"probability": x} for x in model.outer_probability]))
        raise typer.BadParameter(
            f"reproduction mismatch: deterministic digest changed; inspect {current} with tolerance {tolerance:g}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "reproduction.json").write_text(
        json.dumps({"matched": True, "outer_prediction_sha256": digest, "metrics": model.metrics}, indent=2),
        encoding="utf-8",
    )
    print({"matched": True, "output_dir": str(output_dir), "outer_prediction_sha256": digest})


# R1 real-data source lifecycle -------------------------------------------------
sources_app = typer.Typer(help="Inspect the frozen R1 data-source registry", no_args_is_help=True)
study_app = typer.Typer(help="Run evidence-gated R1 studies", no_args_is_help=True)
pennepi_app = typer.Typer(help="Inspect pinned PennEPI case metadata and assets", no_args_is_help=True)
app.add_typer(sources_app, name="sources")
app.add_typer(study_app, name="study")
app.add_typer(pennepi_app, name="pennepi")


@sources_app.command("list")
def sources_list(registry_path: Path | None = None) -> None:
    from neuroconsensus.data_sources.registry import load_registry
    registry = load_registry(registry_path)
    items = []
    for key in registry.keys():
        e = registry.get(key)
        items.append({
            "key": key, "provider": e.provider, "version": e.pinned_version,
            "observed_latest_version": e.observed_latest_version, "license": e.license,
            "role": e.intended_role, "compatibility": e.compatibility_class,
            "status": e.completion_status.value,
        })
    print({"registry": str(registry.source_path), "items": items})


@sources_app.command("inspect")
def sources_inspect(dataset_key: str, registry_path: Path | None = None) -> None:
    from neuroconsensus.data_sources.registry import load_registry
    registry = load_registry(registry_path)
    entry = registry.get(dataset_key)
    print({"dataset_key": dataset_key, **entry.model_dump(mode="json")})


@sources_app.command("access-plan")
def sources_access_plan(dataset_key: str, registry_path: Path | None = None) -> None:
    """Print the exact provider/version acquisition decision tree without transferring data."""
    from neuroconsensus.data_sources.pennsieve import pennsieve_access_plan
    from neuroconsensus.data_sources.registry import load_registry
    registry = load_registry(registry_path)
    entry = registry.get(dataset_key)
    if entry.provider != "pennsieve":
        raise typer.BadParameter("access-plan currently supports pinned Pennsieve releases")
    print(pennsieve_access_plan(dataset_key, entry))


@sources_app.command("snapshot-audit")
def source_snapshot_audit(
    dataset_key: str,
    output: Path | None = None,
    registry_path: Path | None = None,
) -> None:
    """Verify an exact OpenNeuro snapshot/tag/file tree without downloading annexed payloads."""
    from neuroconsensus.data_sources.base import DataSourceError
    from neuroconsensus.data_sources.openneuro import fetch_snapshot_audit
    from neuroconsensus.data_sources.registry import load_registry
    registry = load_registry(registry_path)
    entry = registry.get(dataset_key)
    if entry.provider != "openneuro":
        raise typer.BadParameter("snapshot-audit currently supports canonical OpenNeuro sources")
    try:
        payload = fetch_snapshot_audit(entry)
    except DataSourceError as exc:
        print({"dataset_key": dataset_key, "status": "BLOCKED", "error_code": exc.code, "error": str(exc)})
        raise typer.Exit(2) from exc
    target = output or Path("reports/datasets") / dataset_key / "snapshot-audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"dataset_key": dataset_key, "output": str(target), "status": payload["status"]})


@sources_app.command("metadata-audit")
def source_metadata_audit(
    dataset_key: str,
    output: Path | None = None,
    registry_path: Path | None = None,
) -> None:
    """Inspect Pennsieve metadata/assets without downloading the full dataset."""
    from neuroconsensus.data_sources.pennsieve import fetch_metadata, fetch_release_assets
    from neuroconsensus.data_sources.registry import load_registry
    from neuroconsensus.data_sources.resource_audit import classify_assets, flatten_assets

    registry = load_registry(registry_path)
    entry = registry.get(dataset_key)
    if entry.provider != "pennsieve":
        raise typer.BadParameter("metadata-audit currently targets Pennsieve public releases")
    metadata = fetch_metadata(entry)
    assets = flatten_assets(fetch_release_assets(entry))
    payload = {
        "dataset_key": dataset_key,
        "version": entry.pinned_version,
        "doi": entry.doi,
        "license": entry.license,
        "classification": classify_assets(assets),
        "asset_paths": [a.path for a in assets],
        "metadata": metadata,
        "status": "METADATA_AUDITED",
        "raw_data_acquired": False,
    }
    target = output or Path("reports/datasets") / dataset_key / "metadata-audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"output": str(target), "classification": payload["classification"]})


@pennepi_app.command("list")
def pennepi_list(registry_path: Path | None = None) -> None:
    from neuroconsensus.data_sources.epilepsy_science import load_pennepi_cases
    cases = load_pennepi_cases(registry_path).cases
    print({"cases": [case.model_dump(mode="json") for case in cases]})


@pennepi_app.command("inspect")
def pennepi_inspect(
    case_id: str,
    output_dir: Path = Path("reports/datasets/pennepi/cases"),
    registry_path: Path | None = None,
) -> None:
    from neuroconsensus.data_sources.epilepsy_science import inspect_pennepi_case
    payload = inspect_pennepi_case(case_id, registry_path=registry_path).to_dict()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{case_id}.metadata.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"output": str(target), "status": payload["status"], "asset_summary": payload["asset_summary"]})


@pennepi_app.command("demonstrate-metadata")
def pennepi_demonstrate_metadata(
    output_dir: Path = Path("reports/datasets/pennepi/cases"),
    registry_path: Path | None = None,
) -> None:
    from neuroconsensus.data_sources.epilepsy_science import demonstrate_pennepi_metadata
    summary = demonstrate_pennepi_metadata(output_dir, registry_path=registry_path)
    print(summary)
    if not summary["metadata_acceptance_passed"]:
        raise typer.Exit(2)


@pennepi_app.command("acquire-ieeg")
def pennepi_acquire_ieeg(
    case_id: str,
    s3_uri: str = typer.Option(..., "--s3-uri", help="Pinned Pennsieve Discover S3 URI copied from Get Dataset"),
    data_root: Path = Path("data"),
    registry_path: Path | None = None,
) -> None:
    from neuroconsensus.data_sources.epilepsy_science import acquire_pennepi_ieeg_subset, get_pennepi_case
    case = get_pennepi_case(case_id, registry_path)
    destination = data_root / "raw" / "pennepi" / case_id / f"v{case.version}" / "source"
    result = acquire_pennepi_ieeg_subset(case_id, s3_uri=s3_uri, destination=destination, registry_path=registry_path)
    print(result)


@pennepi_app.command("process-ieeg")
def pennepi_process_ieeg(
    case_id: str,
    data_root: Path = Path("data"),
    output_dir: Path = Path("reports/datasets/pennepi/cases"),
    registry_path: Path | None = None,
) -> None:
    """Audit and bounded-preflight a selectively acquired PennEPI iEEG case without inventing labels."""
    from neuroconsensus.data_sources.epilepsy_science import get_pennepi_case
    from neuroconsensus.io.bids_audit import audit_bids, write_audit
    from neuroconsensus.validation.preflight import run_preflight, write_preflight_report
    case = get_pennepi_case(case_id, registry_path)
    source = data_root / "raw" / "pennepi" / case_id / f"v{case.version}" / "source"
    if not source.exists():
        raise typer.BadParameter("PennEPI case iEEG subset is not acquired")
    case_output = output_dir / case_id
    case_output.mkdir(parents=True, exist_ok=True)
    audit = audit_bids(source, deep_hash=False, inspect_recordings=True)
    write_audit(audit, case_output / "audit.json", case_output / "audit.html")
    if not audit.passed:
        print({"case_id": case_id, "status": "AUDIT_FAILED", "analysis": "NOT_PERFORMED"})
        raise typer.Exit(2)
    preflight = run_preflight(source)
    write_preflight_report(preflight, json_path=case_output / "preflight-patient.json", html_path=case_output / "preflight-patient.html")
    feature_status = "NOT_ESTIMABLE_NO_COMPATIBLE_SEIZURE_EVENT"
    feature_rows = 0
    feature_error = None
    if preflight.passed_automated:
        try:
            # This is label-free raw-signal processing. It runs only when the selected case contains
            # an explicit, unambiguous EEG seizure-onset event; absence/incompatibility is preserved
            # as NOT_ESTIMABLE rather than inferred from signal amplitude.
            features, extraction = extract_bids_inference_feature_table(source)
            feature_path = case_output / "raw-ieeg-inference-features.csv"
            _write_bytes(feature_path, rows_to_safe_csv(features.to_dict(orient="records")))
            (case_output / "raw-ieeg-inference-features-summary.json").write_text(
                json.dumps(extraction.__dict__, indent=2, sort_keys=True), encoding="utf-8"
            )
            feature_rows = len(features)
            feature_status = "FULL_RAW_IEEG_FEATURE_PROCESSING_COMPLETED"
        except Exception as exc:
            feature_error = f"{type(exc).__name__}: {exc}"
    payload = {
        "case_id": case_id,
        "audit_passed": audit.passed,
        "preflight_passed_automated": preflight.passed_automated,
        "patient_id": preflight.patient_id,
        "feature_extraction_status": feature_status,
        "feature_rows": feature_rows,
        "feature_error": feature_error,
        "feature_semantics": "label-free ictal raw-signal features only when explicit compatible EEG onset exists",
        "manual_signoff_required_for_claim": True,
    }
    (case_output / "processing-status.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(payload)
    if not preflight.passed_automated:
        raise typer.Exit(2)


@app.command("r1-doctor")
def r1_doctor(
    data_root: Path = Path("data"),
    minimum_free_gb: float = typer.Option(100.0, "--minimum-free-gb"),
    profile: str = typer.Option("full", "--profile", help="pennsieve530, external, or full"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Diagnose a specific real-data R1 execution boundary without exposing secrets."""
    from neuroconsensus.diagnostics import realdata_doctor
    try:
        payload = realdata_doctor(data_root=data_root, minimum_free_gb=minimum_free_gb, profile=profile)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--profile") from exc
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(payload)
    if payload["status"] != "READY":
        raise typer.Exit(2)


@app.command("acquire")
def acquire_source(
    dataset_key: str,
    version: str | None = typer.Option(None, help="Must equal the frozen registry pin"),
    data_root: Path = Path("data"),
    license_attested: bool = typer.Option(False, "--license-attested", help="Acknowledge the source license before transfer"),
    max_bytes: int | None = typer.Option(None, help="Optional hard byte ceiling"),
    s3_uri: str | None = typer.Option(None, "--s3-uri", help="Explicit Pennsieve rehydrated requester-pays S3 URI for a pinned historical version"),
    versioned_objects: bool = typer.Option(False, "--versioned-objects", help="Fetch Pennsieve 530 v1 as individually version-pinned, resumable S3 objects"),
    use_nemar_mirror: bool = typer.Option(False, "--nemar-mirror", help="Use an explicitly registered NEMAR mirror only when it derives from the exact pinned OpenNeuro snapshot"),
) -> None:
    """Acquire a frozen real-data source without silent version substitution."""
    from neuroconsensus.data_sources.acquire import acquire_registered_source
    from neuroconsensus.data_sources.base import DataSourceError
    try:
        summary = acquire_registered_source(
            dataset_key, data_root=data_root, requested_version=version,
            license_attested=license_attested, max_bytes=max_bytes,
            on_progress=lambda done, total: None,
            pennsieve_s3_uri=s3_uri,
            pennsieve_versioned_objects=versioned_objects,
            use_nemar_mirror=use_nemar_mirror,
        )
    except DataSourceError as exc:
        print({
            "dataset_key": dataset_key,
            "status": "BLOCKED",
            "error_code": exc.code,
            "error": str(exc),
        })
        raise typer.Exit(2) from exc
    print(summary.to_dict())


@app.command("verify-source")
def verify_source(dataset_key: str, data_root: Path = Path("data")) -> None:
    from neuroconsensus.data_sources.acquire import verify_registered_source
    result = verify_registered_source(dataset_key, data_root=data_root)
    print(result)
    if not result.get("passed"):
        raise typer.Exit(2)


@app.command("cohort-preflight")
def cohort_preflight(
    dataset_key: str,
    data_root: Path = Path("data"),
    output_dir: Path = Path("reports/datasets"),
    annotations: Path | None = typer.Option(None, "--annotations"),
    min_disagreement_patients: int = typer.Option(5, "--min-disagreement-patients"),
) -> None:
    """Inventory every local recording and enforce the primary expert-vote gate."""
    from neuroconsensus.data_sources.acquire import acquisition_root
    from neuroconsensus.data_sources.bids_roots import pennsieve_bids_root
    from neuroconsensus.data_sources.registry import load_registry
    from neuroconsensus.validation.cohort_gate import run_cohort_gate, write_cohort_report
    entry = load_registry().get(dataset_key)
    source = acquisition_root(data_root, dataset_key, entry.pinned_version) / "source"
    if dataset_key.startswith("pennsieve-") and source.exists():
        source = pennsieve_bids_root(source)
    report = run_cohort_gate(source, annotations_path=annotations,
                             min_disagreement_patients=min_disagreement_patients)
    destination = output_dir / dataset_key / "cohort-preflight.json"
    write_cohort_report(report, destination)
    print({"dataset_key": dataset_key, "passed": report["passed"], "report": str(destination),
           "failures": report["hard_gate_failures"]})
    if not report["passed"]:
        raise typer.Exit(2)


@app.command("inspect-patient")
def inspect_patient(
    dataset_key: str,
    patient: str | None = None,
    data_root: Path = Path("data"),
    output_dir: Path = Path("reports/datasets"),
) -> None:
    """Run deterministic bounded one-patient preflight; manual signoff remains separate."""
    from neuroconsensus.data_sources.acquire import acquisition_root
    from neuroconsensus.data_sources.bids_roots import pennsieve_bids_root
    from neuroconsensus.data_sources.registry import load_registry
    from neuroconsensus.validation.preflight import run_preflight, write_preflight_report
    registry = load_registry(); entry = registry.get(dataset_key)
    source = acquisition_root(data_root, dataset_key, entry.pinned_version) / "source"
    if not source.exists():
        raise typer.BadParameter("dataset is not acquired")
    if dataset_key.startswith("pennsieve-"):
        source = pennsieve_bids_root(source)
    result = run_preflight(source, patient=patient)
    destination = output_dir / dataset_key
    write_preflight_report(
        result,
        json_path=destination / "preflight-patient.json",
        html_path=destination / "preflight-patient.html",
    )
    print({
        "dataset_key": dataset_key, "patient": result.patient_id,
        "automated_audit_passed": result.passed_automated,
        "manual_signoff_required": True,
        "json_report": str(destination / "preflight-patient.json"),
        "html_report": str(destination / "preflight-patient.html"),
    })
    if not result.passed_automated:
        raise typer.Exit(2)


@app.command("signoff-preflight")
def signoff_preflight(
    dataset_key: str,
    preflight_report: Path = typer.Option(..., "--preflight-report"),
    reviewer: str = typer.Option(..., "--reviewer"),
    rationale: str = typer.Option(..., "--rationale"),
    disposition: Literal["PASS", "FAIL"] = typer.Option(..., "--disposition"),
    confirm_trace: bool = typer.Option(False, "--confirm-trace", help="Confirm bounded raw-trace morphology/units were manually reviewed"),
    confirm_montage: bool = typer.Option(False, "--confirm-montage", help="Confirm reference and bipolar montage were manually reviewed"),
    confirm_timing: bool = typer.Option(False, "--confirm-timing", help="Confirm seizure/event timing and annotation alignment were manually reviewed"),
    confirm_artifacts: bool = typer.Option(False, "--confirm-artifacts", help="Confirm artifact/QC behavior was manually reviewed"),
    confirm_coordinates: bool = typer.Option(False, "--confirm-coordinates", help="Confirm coordinate provenance or explicit coordinate unavailability was manually reviewed"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Create an auditable human preflight disposition after reviewing the generated HTML.

    This command cannot be used as an automated self-approval: all five review attestations are
    explicit operator inputs, and the signoff is bound to the SHA-256 of the reviewed preflight JSON.
    """
    from datetime import UTC, datetime

    if not preflight_report.exists():
        raise typer.BadParameter(f"preflight evidence does not exist: {preflight_report}")
    preflight = json.loads(preflight_report.read_text(encoding="utf-8"))
    if preflight.get("passed_automated") is not True and disposition == "PASS":
        raise typer.BadParameter("cannot PASS a preflight whose automated engineering checks failed")
    confirmations = {
        "raw_trace_morphology_and_units": confirm_trace,
        "reference_and_montage": confirm_montage,
        "seizure_marker_and_annotation_alignment": confirm_timing,
        "artifact_handling": confirm_artifacts,
        "coordinate_space_provenance_or_unavailability": confirm_coordinates,
    }
    if disposition == "PASS" and not all(confirmations.values()):
        missing = [name for name, ok in confirmations.items() if not ok]
        raise typer.BadParameter(
            "PASS requires explicit manual confirmation of every review item; missing: " + ", ".join(missing)
        )
    if not reviewer.strip() or not rationale.strip():
        raise typer.BadParameter("reviewer and rationale must be non-empty")
    target = output or Path("reports/datasets") / dataset_key / "preflight-manual-signoff.json"
    payload = {
        "schema_version": 1,
        "dataset_key": dataset_key,
        "patient_id": preflight.get("patient_id"),
        "reviewer": reviewer.strip(),
        "signed_at": datetime.now(UTC).isoformat(),
        "disposition": disposition,
        "rationale": rationale.strip(),
        "reviewed_preflight_report": str(preflight_report.resolve()),
        "reviewed_preflight_sha256": sha256_file(preflight_report),
        "manual_checks": confirmations,
        "automated_preflight_passed": preflight.get("passed_automated") is True,
        "research_use_only": True,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"dataset_key": dataset_key, "patient": payload["patient_id"], "disposition": disposition, "output": str(target)})


@app.command("canonicalize-source")
def canonicalize_source(
    dataset_key: str,
    data_root: Path = Path("data"),
    derived_root: Path = Path("data/derived"),
) -> None:
    """Canonicalize source annotations into derived storage without modifying immutable raw data."""
    from neuroconsensus.data_sources.acquire import acquisition_root
    from neuroconsensus.data_sources.bids_roots import pennsieve_bids_root
    from neuroconsensus.data_sources.importers.pennsieve530 import canonicalize_pennsieve530
    from neuroconsensus.data_sources.registry import load_registry
    if dataset_key not in {"pennsieve-530", "pennsieve-530-v2-shadow"}:
        raise typer.BadParameter("no source-specific canonicalizer is defined for this dataset")
    entry = load_registry().get(dataset_key)
    source = acquisition_root(data_root, dataset_key, entry.pinned_version) / "source"
    if not source.exists():
        raise typer.BadParameter("dataset is not acquired")
    source = pennsieve_bids_root(source)
    output = derived_root / dataset_key / entry.pinned_version / "neuroconsensus_annotations.tsv"
    result = canonicalize_pennsieve530(source, output=output)
    print({"raw_modified": False, **result.to_dict()})


@app.command("validate-source-paper")
def validate_source_paper(
    dataset_key: str,
    annotation_tsv: Path = Path("data/derived/pennsieve-530/1/neuroconsensus_annotations.tsv"),
    output_dir: Path = Path("reports/datasets/pennsieve-530"),
) -> None:
    """Reproduce the frozen source technical-validation gate before confirmatory modeling."""
    from neuroconsensus.validation.source_agreement import reproduce_dataset530_agreement, write_source_validation_report
    if dataset_key != "pennsieve-530":
        raise typer.BadParameter("source-paper agreement reproduction is frozen only for pennsieve-530")
    if not annotation_tsv.exists():
        raise typer.BadParameter("canonical annotation table does not exist; run canonicalize-source first")
    protocol = Path(__file__).resolve().parents[1] / "configs/datasets/pennsieve-530-source-validation.yaml"
    result = reproduce_dataset530_agreement(annotation_tsv, protocol)
    write_source_validation_report(
        result,
        json_path=output_dir / "source-validation.json",
        html_path=output_dir / "source-validation.html",
    )
    print({"passed": result["passed"], "comparisons": result["comparisons"], "output_dir": str(output_dir)})
    if not result["passed"]:
        raise typer.Exit(2)


@app.command("validate-source-reference")
def validate_source_reference(
    pickle_path: Path,
    output: Path = Path("reports/datasets/pennsieve-530/reference-agreement.json"),
    center: str = "HUP",
) -> None:
    """Run the authors' shipped processed-consensus reliability analysis as a reference-only cross-check."""
    from neuroconsensus.validation.reference_agreement import (
        ReferenceAgreementError,
        reproduce_authors_reference_pickle,
        write_reference_agreement_report,
    )

    try:
        result = reproduce_authors_reference_pickle(pickle_path, center=center)
    except ReferenceAgreementError as exc:
        raise typer.BadParameter(str(exc)) from exc
    write_reference_agreement_report(result, output)
    print({
        "status": result["status"],
        "automatic_frozen_v1_gate": result["automatic_frozen_v1_gate"],
        "reference_branch_declared_cohort": result["reference_branch_declared_cohort"],
        "summary": result["summary"],
        "output": str(output),
    })


@app.command("assess-overlap")
def assess_overlap(
    source_key: str,
    target_key: str,
    data_root: Path = Path("data"),
    output: Path = Path("reports/studies/overlap.json"),
) -> None:
    """Build deidentified patient identity registries and fail closed on unresolved overlap."""
    from neuroconsensus.data_sources.acquire import acquisition_root
    from neuroconsensus.data_sources.overlap import assess_dataset_overlap, identity_registry_from_bids
    from neuroconsensus.data_sources.registry import load_registry
    registry = load_registry()
    a = registry.get(source_key); b = registry.get(target_key)
    source_root = acquisition_root(data_root, source_key, a.pinned_version) / "source"
    target_root = acquisition_root(data_root, target_key, b.pinned_version) / "source"
    if not source_root.exists() or not target_root.exists():
        raise typer.BadParameter("both datasets must be acquired before overlap assessment")
    result = assess_dataset_overlap(
        identity_registry_from_bids(source_root, dataset_key=source_key, source_publication=a.source_publication),
        identity_registry_from_bids(target_root, dataset_key=target_key, source_publication=b.source_publication),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"source_dataset_key": source_key, "target_dataset_key": target_key, **result}, indent=2, sort_keys=True), encoding="utf-8")
    print({"status": result["status"], "output": str(output), "flagged_pairs": len(result.get("flagged_pairs", []))})


@study_app.command("primary")
def study_primary(
    feature_table: Path,
    cohort_report: Path = typer.Option(..., "--cohort-report", help="Passing complete-cohort preflight report"),
    dataset: str = typer.Option("pennsieve-530", "--dataset"),
    source_validation_report: Path = typer.Option(Path("reports/datasets/pennsieve-530/source-validation.json"), "--source-validation-report"),
    preflight_report: Path = typer.Option(Path("reports/datasets/pennsieve-530/preflight-patient.json"), "--preflight-report"),
    manual_signoff: Path = typer.Option(..., "--manual-signoff", help="JSON with disposition=PASS, patient_id, reviewer, signed_at, rationale"),
    output_dir: Path = Path("reports/studies/primary"),
    bootstrap_replicates: int = 2000,
    dataset_manifest: Path = typer.Option(Path("data/raw/pennsieve-530/v1/manifest.json"), "--dataset-manifest"),
    dataset_provenance: Path = typer.Option(Path("data/raw/pennsieve-530/v1/provenance.json"), "--dataset-provenance"),
    raw_bids_root: Path = typer.Option(Path("data/raw/pennsieve-530/v1/source"), "--raw-bids-root"),
    canonical_annotation_tsv: Path = typer.Option(
        Path("data/derived/pennsieve-530/1/neuroconsensus_annotations.tsv"), "--canonical-annotation-tsv"
    ),
) -> None:
    """Run the frozen majority-vs-multi-rater confirmatory comparison only after evidence gates."""
    if dataset != "pennsieve-530":
        raise typer.BadParameter("the R1 central multi-rater hypothesis is frozen to pennsieve-530")
    if not cohort_report.exists():
        raise typer.BadParameter("complete-cohort preflight evidence is missing")
    cohort_gate = json.loads(cohort_report.read_text(encoding="utf-8"))
    if cohort_gate.get("passed") is not True or cohort_gate.get("hard_gate_failures"):
        raise typer.BadParameter("complete-cohort preflight hard gates did not pass")
    if cohort_gate.get("annotation_unit") != "bipolar" or cohort_gate.get("expert_denominator_status") != "explicit bipolar decisions":
        raise typer.BadParameter("primary bipolar target requires verified per-channel expert decisions")
    for path, label in ((source_validation_report, "source validation"), (preflight_report, "preflight"), (manual_signoff, "manual signoff")):
        if not path.exists(): raise typer.BadParameter(f"{label} evidence is missing: {path}")
    source_validation = json.loads(source_validation_report.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_report.read_text(encoding="utf-8"))
    signoff = json.loads(manual_signoff.read_text(encoding="utf-8"))
    if source_validation.get("passed") is not True:
        raise typer.BadParameter("Pennsieve 530 source technical-validation gate did not pass")
    if preflight.get("passed_automated") is not True:
        raise typer.BadParameter("automated one-patient preflight did not pass")
    if signoff.get("disposition") != "PASS" or str(signoff.get("patient_id", "")).removeprefix("sub-") != str(preflight.get("patient_id", "")).removeprefix("sub-"):
        raise typer.BadParameter("manual preflight signoff is missing, failed, or for a different patient")
    if signoff.get("reviewed_preflight_sha256") != sha256_file(preflight_report):
        raise typer.BadParameter("manual signoff is not bound to the exact preflight report supplied to this study")
    manual_checks = signoff.get("manual_checks") or {}
    if not manual_checks or not all(bool(v) for v in manual_checks.values()):
        raise typer.BadParameter("manual signoff does not contain complete explicit review attestations")
    if not raw_bids_root.exists():
        raise typer.BadParameter(f"raw BIDS root is unavailable: {raw_bids_root}")
    from neuroconsensus.data_sources.bids_roots import pennsieve_bids_root
    raw_bids_root = pennsieve_bids_root(raw_bids_root)
    if not canonical_annotation_tsv.exists():
        raise typer.BadParameter(f"canonical derived annotation table is unavailable: {canonical_annotation_tsv}")
    dataset_evidence = _dataset_evidence(dataset, dataset_manifest, dataset_provenance)
    frame = pd.read_csv(feature_table)
    result, outer_predictions = primary_hard_vs_soft_with_predictions(
        frame, target="onset", n_boot=bootstrap_replicates
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "outer-fold-predictions.csv"
    _write_bytes(prediction_path, rows_to_safe_csv(outer_predictions.to_dict(orient="records")))
    calibration_path = output_dir / "calibration-curves.json"
    calibration_path.write_text(json.dumps(result["calibration"], indent=2, sort_keys=True), encoding="utf-8")
    folds_dir = Path("artifacts/folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    fold_path = folds_dir / "pennsieve530_primary_folds.csv"
    fold_rows = [
        {"fold_id": i + 1, "held_out_patient": patient, "outer_scheme": "leave-one-patient-out"}
        for i, patient in enumerate(sorted(frame["patient_id"].astype(str).unique()))
    ]
    _write_bytes(fold_path, rows_to_safe_csv(fold_rows))
    result_path = output_dir / "primary-comparison.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    canonical_result = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()
    env = runtime_environment(Path.cwd())
    receipt = {
        "receipt_version": 2,
        "operation": "r1-primary",
        "protocol_version": "R1-frozen-2026-07-25",
        "dataset_key": dataset,
        "dataset_fingerprints": {dataset: dataset_evidence["dataset_fingerprint"]},
        "dataset_versions": {dataset: dataset_evidence["dataset_version"]},
        "source_dois": {dataset: dataset_evidence["source_doi"]},
        "licenses": {dataset: dataset_evidence["license"]},
        "dataset_manifest_sha256": dataset_evidence["manifest_sha256"],
        "dataset_provenance_sha256": dataset_evidence.get("provenance_sha256"),
        "feature_table": str(feature_table.resolve()),
        "feature_table_sha256": sha256_file(feature_table),
        "raw_bids_root": str(raw_bids_root.resolve()),
        "canonical_annotation_tsv": str(canonical_annotation_tsv.resolve()),
        "canonical_annotation_sha256": sha256_file(canonical_annotation_tsv),
        "feature_extraction_config": "primary-100hz-v1",
        "source_validation_report_sha256": sha256_file(source_validation_report),
        "preflight_report_sha256": sha256_file(preflight_report),
        "manual_signoff_sha256": sha256_file(manual_signoff),
        "bootstrap_replicates": bootstrap_replicates,
        "result_sha256": hashlib.sha256(canonical_result).hexdigest(),
        "fold_assignments": str(fold_path.resolve()),
        "fold_assignments_sha256": sha256_file(fold_path),
        "generated_artifact_hashes": artifact_hashes({
            "primary_comparison": result_path,
            "outer_predictions": prediction_path,
            "calibration_curves": calibration_path,
            "outer_folds": fold_path,
        }),
        "runtime": env,
        "seed_policy": {"model": "fixed internal seeds", "paired_patient_bootstrap": 2026},
        "calibration": "nested patient-exclusive; final artifact calibrator fitted from source OOF only",
        "ood_reference": "training/source patients only",
        "clinical_use": "PROHIBITED",
    }
    receipt_path = output_dir / "analysis-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print({"dataset": dataset, "output_dir": str(output_dir), "result": result, "receipt": str(receipt_path)})


@study_app.command("domain-shift")
def study_domain_shift(
    source_features: Path,
    target_features: Path,
    train: str = typer.Option(..., "--train"),
    test: str = typer.Option(..., "--test"),
    feature_prefix: str = typer.Option("onset", "--feature-prefix"),
    output_dir: Path = Path("reports/studies/domain_shift"),
) -> None:
    """Quantify source-only-referenced feature/acquisition shift without fitting target statistics."""
    from neuroconsensus.studies.domain_shift import compute_domain_shift
    source = pd.read_csv(source_features); target = pd.read_csv(target_features)
    rows, report = compute_domain_shift(
        source, target, source_dataset=train, target_dataset=test, feature_prefix=feature_prefix
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{train}_to_{test}"
    _write_bytes(output_dir / f"{stem}_distances.csv", rows_to_safe_csv(rows.to_dict(orient="records")))
    payload = report.__dict__
    (output_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print({"output_dir": str(output_dir), **payload})


@study_app.command("external")
def study_external(
    source_features: Path,
    target_features: Path,
    train: str = typer.Option(..., "--train"),
    test: str = typer.Option(..., "--test"),
    overlap_evidence: Path = typer.Option(..., "--overlap-evidence", help="Persisted overlap assessment JSON; client text assertions are not accepted"),
    target_definition: str = typer.Option(..., help="Exact target semantics, e.g. clinical SOZ consensus"),
    model_profile: str = typer.Option("NC-ONSET-CROSSCOHORT-CORE", "--model-profile"),
    output_dir: Path = Path("reports/studies/external"),
    source_manifest: Path = typer.Option(..., "--source-manifest"),
    target_manifest: Path = typer.Option(..., "--target-manifest"),
    source_provenance: Path | None = typer.Option(None, "--source-provenance"),
    target_provenance: Path | None = typer.Option(None, "--target-provenance"),
) -> None:
    from neuroconsensus.data_sources.overlap import OverlapStatus
    from neuroconsensus.studies.external import validate_external_transfer
    if not overlap_evidence.exists():
        raise typer.BadParameter("persisted overlap evidence file is required")
    overlap = json.loads(overlap_evidence.read_text(encoding="utf-8"))
    if overlap.get("source_dataset_key") != train or overlap.get("target_dataset_key") != test:
        raise typer.BadParameter("overlap evidence does not match the requested source/target datasets")
    if overlap.get("status") != OverlapStatus.NO_EVIDENCE_OF_OVERLAP.value:
        raise typer.BadParameter(f"independent external validation blocked by overlap status {overlap.get('status', 'UNRESOLVED')}")
    source_evidence = _dataset_evidence(train, source_manifest, source_provenance)
    target_evidence = _dataset_evidence(test, target_manifest, target_provenance)
    source = pd.read_csv(source_features); target_frame = pd.read_csv(target_features)
    result = validate_external_transfer(
        source, target_frame, source_dataset=train, target_dataset=test,
        overlap_status=OverlapStatus.NO_EVIDENCE_OF_OVERLAP, target_definition=target_definition,
        model_profile=model_profile,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / f"{train}_to_{test}_predictions.csv"
    meta_path = output_dir / f"{train}_to_{test}.json"
    _write_bytes(prediction_path, rows_to_safe_csv(result.predictions.to_dict(orient="records")))
    meta = {k:v for k,v in result.__dict__.items() if k != "predictions"}
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    env = runtime_environment(Path.cwd())
    receipt = {
        "receipt_version": 2,
        "operation": "r1-external-validation",
        "protocol_version": "R1-frozen-2026-07-25",
        "model_profile": model_profile,
        "source_dataset": source_evidence,
        "target_dataset": target_evidence,
        "source_feature_table": str(source_features.resolve()),
        "source_feature_table_sha256": sha256_file(source_features),
        "target_feature_table": str(target_features.resolve()),
        "target_feature_table_sha256": sha256_file(target_features),
        "overlap_evidence_sha256": sha256_file(overlap_evidence),
        "target_definition": target_definition,
        "runtime": env,
        "generated_artifact_hashes": artifact_hashes({"predictions": prediction_path, "metrics": meta_path}),
        "clinical_use": "PROHIBITED",
    }
    receipt_path = output_dir / f"{train}_to_{test}_analysis-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print({**meta, "receipt": str(receipt_path)})


if __name__ == "__main__":
    app()
