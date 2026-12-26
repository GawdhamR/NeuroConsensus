"""R1 real-data source and study control plane

Revision ID: 6f2d1a9c4b77
Revises: 3ce0e79f8757
Create Date: 2026-07-25
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "6f2d1a9c4b77"
down_revision: Union[str, None] = "3ce0e79f8757"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _ix(table: str, *columns: str) -> None:
    for column in columns:
        op.create_index(op.f(f"ix_{table}_{column}"), table, [column], unique=False)


def upgrade() -> None:
    op.create_table("data_sources",
        sa.Column("source_key", sa.String(120), nullable=False), sa.Column("canonical_name", sa.String(255), nullable=False),
        sa.Column("provider", sa.String(80), nullable=False), sa.Column("provider_dataset_id", sa.String(120), nullable=False),
        sa.Column("canonical_url", sa.String(1024), nullable=False), sa.Column("doi", sa.String(255), nullable=True),
        sa.Column("intended_role", sa.String(120), nullable=False), sa.Column("registry_metadata_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False), sa.UniqueConstraint("source_key", name="uq_data_source_key"))
    _ix("data_sources", "source_key")
    op.create_table("data_source_versions",
        sa.Column("data_source_id", sa.String(36), nullable=False), sa.Column("version", sa.String(80), nullable=False),
        sa.Column("observed_latest_version", sa.String(80), nullable=True), sa.Column("is_protocol_pin", sa.Boolean(), nullable=False),
        sa.Column("completion_status", sa.String(50), nullable=False), sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("data_source_id", "version", name="uq_data_source_version"))
    _ix("data_source_versions", "data_source_id")
    op.create_table("source_licenses",
        sa.Column("data_source_version_id", sa.String(36), nullable=False), sa.Column("license_id", sa.String(120), nullable=False),
        sa.Column("attribution_required", sa.Boolean(), nullable=True), sa.Column("commercial_use_allowed", sa.Boolean(), nullable=True),
        sa.Column("share_alike_required", sa.Boolean(), nullable=True), sa.Column("redistribution_allowed", sa.Boolean(), nullable=True),
        sa.Column("derived_redistribution_allowed", sa.Boolean(), nullable=True), sa.Column("model_weight_redistribution_allowed", sa.Boolean(), nullable=True),
        sa.Column("evidence_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("source_licenses", "data_source_version_id")
    op.create_table("acquisitions",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("data_source_version_id", sa.String(36), nullable=False),
        sa.Column("dataset_id", sa.String(36), nullable=True), sa.Column("job_id", sa.String(36), nullable=True),
        sa.Column("state", sa.String(40), nullable=False), sa.Column("storage_root", sa.String(1024), nullable=True),
        sa.Column("bytes_total", sa.Integer(), nullable=True), sa.Column("files_total", sa.Integer(), nullable=True),
        sa.Column("manifest_sha256", sa.String(64), nullable=True), sa.Column("dataset_fingerprint", sa.String(64), nullable=True),
        sa.Column("error_code", sa.String(120), nullable=True), sa.Column("details_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("acquisitions", "workspace_id", "data_source_version_id", "dataset_id", "job_id")
    op.create_table("acquisition_files",
        sa.Column("acquisition_id", sa.String(36), nullable=False), sa.Column("relative_path", sa.String(2048), nullable=False),
        sa.Column("bytes", sa.Integer(), nullable=False), sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("source_uri", sa.String(2048), nullable=True), sa.Column("etag", sa.String(255), nullable=True),
        sa.Column("local_object_key", sa.String(2048), nullable=True), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("acquisition_files", "acquisition_id")
    op.create_table("dataset_fingerprints",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("dataset_id", sa.String(36), nullable=False),
        sa.Column("data_source_version_id", sa.String(36), nullable=True), sa.Column("fingerprint_sha256", sa.String(64), nullable=False),
        sa.Column("importer_schema_version", sa.String(80), nullable=False), sa.Column("manifest_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("dataset_fingerprints", "workspace_id", "dataset_id", "data_source_version_id", "fingerprint_sha256")
    op.create_table("dataset_audits",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("dataset_id", sa.String(36), nullable=False),
        sa.Column("dataset_fingerprint", sa.String(64), nullable=True), sa.Column("status", sa.String(50), nullable=False),
        sa.Column("report_artifact_id", sa.String(36), nullable=True), sa.Column("details_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("dataset_audits", "workspace_id", "dataset_id", "dataset_fingerprint")
    op.create_table("dataset_compatibilities",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("dataset_id", sa.String(36), nullable=False),
        sa.Column("source_key", sa.String(120), nullable=False), sa.Column("compatibility_class", sa.String(80), nullable=False),
        sa.Column("target_definition", sa.Text(), nullable=True), sa.Column("warnings_json", sa.JSON(), nullable=False),
        sa.Column("details_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("dataset_compatibilities", "workspace_id", "dataset_id")
    op.create_table("cohorts",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("name", sa.String(255), nullable=False),
        sa.Column("role", sa.String(120), nullable=False), sa.Column("frozen", sa.Boolean(), nullable=False),
        sa.Column("definition_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("cohorts", "workspace_id")
    op.create_table("cohort_memberships",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("cohort_id", sa.String(36), nullable=False),
        sa.Column("dataset_id", sa.String(36), nullable=False), sa.Column("patient_id", sa.String(36), nullable=False),
        sa.Column("inclusion_status", sa.String(40), nullable=False), sa.Column("exclusion_code", sa.String(120), nullable=True),
        sa.Column("exclusion_reason", sa.Text(), nullable=True), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("cohort_id", "dataset_id", "patient_id", name="uq_cohort_membership"))
    _ix("cohort_memberships", "workspace_id", "cohort_id", "dataset_id", "patient_id")
    op.create_table("potential_dataset_overlaps",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("source_dataset_key", sa.String(120), nullable=False),
        sa.Column("target_dataset_key", sa.String(120), nullable=False), sa.Column("status", sa.String(50), nullable=False),
        sa.Column("evidence_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("potential_dataset_overlaps", "workspace_id")
    op.create_table("study_definitions",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("name", sa.String(255), nullable=False),
        sa.Column("study_type", sa.String(100), nullable=False), sa.Column("protocol_version", sa.String(100), nullable=False),
        sa.Column("frozen", sa.Boolean(), nullable=False), sa.Column("definition_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("study_definitions", "workspace_id")
    op.create_table("study_runs",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("study_definition_id", sa.String(36), nullable=False),
        sa.Column("job_id", sa.String(36), nullable=True), sa.Column("state", sa.String(40), nullable=False),
        sa.Column("source_dataset_key", sa.String(120), nullable=True), sa.Column("target_dataset_key", sa.String(120), nullable=True),
        sa.Column("receipt_artifact_id", sa.String(36), nullable=True), sa.Column("result_json", sa.JSON(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("study_runs", "workspace_id", "study_definition_id", "job_id")
    op.create_table("fold_assignments",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("study_run_id", sa.String(36), nullable=False),
        sa.Column("dataset_key", sa.String(120), nullable=False), sa.Column("patient_id", sa.String(255), nullable=False),
        sa.Column("outer_fold", sa.String(120), nullable=False), sa.Column("split", sa.String(20), nullable=False),
        sa.Column("assignment_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("fold_assignments", "workspace_id", "study_run_id")
    op.create_table("external_validation_runs",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("study_run_id", sa.String(36), nullable=False),
        sa.Column("source_dataset_key", sa.String(120), nullable=False), sa.Column("target_dataset_key", sa.String(120), nullable=False),
        sa.Column("overlap_status", sa.String(50), nullable=False), sa.Column("frozen_model_id", sa.String(36), nullable=True),
        sa.Column("target_definition", sa.Text(), nullable=False), sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("calibration_shift_json", sa.JSON(), nullable=False), sa.Column("ood_json", sa.JSON(), nullable=False),
        sa.Column("abstention_json", sa.JSON(), nullable=False), sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("external_validation_runs", "workspace_id", "study_run_id")
    for table, extra_cols in [
        ("dataset_metrics", [sa.Column("dataset_key", sa.String(120), nullable=False)]),
        ("patient_metrics", [sa.Column("dataset_key", sa.String(120), nullable=False), sa.Column("patient_id", sa.String(255), nullable=False)]),
        ("seizure_metrics", [sa.Column("dataset_key", sa.String(120), nullable=False), sa.Column("patient_id", sa.String(255), nullable=False), sa.Column("seizure_id", sa.String(255), nullable=False)]),
    ]:
        op.create_table(table,
            sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("study_run_id", sa.String(36), nullable=False),
            *extra_cols, sa.Column("metric_name", sa.String(120), nullable=False), sa.Column("metric_value", sa.Float(), nullable=True),
            sa.Column("estimable", sa.Boolean(), nullable=False), sa.Column("details_json", sa.JSON(), nullable=False),
            sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
        _ix(table, "workspace_id", "study_run_id")
    op.create_table("protocol_deviations",
        sa.Column("workspace_id", sa.String(36), nullable=False), sa.Column("study_definition_id", sa.String(36), nullable=True),
        sa.Column("study_run_id", sa.String(36), nullable=True), sa.Column("deviation_code", sa.String(120), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False), sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("amendment_reference", sa.String(1024), nullable=True), sa.Column("approved_before_rerun", sa.Boolean(), nullable=False),
        sa.Column("id", sa.String(36), primary_key=True), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    _ix("protocol_deviations", "workspace_id", "study_definition_id", "study_run_id")


def downgrade() -> None:
    for table in [
        "protocol_deviations", "seizure_metrics", "patient_metrics", "dataset_metrics", "external_validation_runs",
        "fold_assignments", "study_runs", "study_definitions", "potential_dataset_overlaps", "cohort_memberships",
        "cohorts", "dataset_compatibilities", "dataset_audits", "dataset_fingerprints", "acquisition_files",
        "acquisitions", "source_licenses", "data_source_versions", "data_sources",
    ]:
        op.drop_table(table)
