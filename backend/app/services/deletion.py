from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.app.database.models import (
    AnalysisConfiguration,
    AnnotationSet,
    AnnotatorDecision,
    Artifact,
    CalibrationVersion,
    Channel,
    DatasetVersion,
    FeatureSetVersion,
    ModelVersion,
    Patient,
    Prediction,
    Report,
    ReviewDisposition,
    Seizure,
    UncertaintyComponent,
    Upload,
)
from backend.app.storage.base import Storage


def purge_dataset_derived_data(db: Session, storage: Storage, *, workspace_id: str, dataset_id: str) -> dict:
    """Delete managed raw/derived objects and mutable scientific records for one dataset.

    The Dataset tombstone and AuditEvent history are intentionally preserved by the caller.
    Deleting an object-store key is idempotent; metadata is removed only after the delete
    request has been issued for every known managed key.
    """
    artifact_ids: set[str] = set()
    storage_keys: set[str] = set()

    versions = db.scalars(select(DatasetVersion).where(DatasetVersion.workspace_id==workspace_id, DatasetVersion.dataset_id==dataset_id)).all()
    uploads = db.scalars(select(Upload).where(Upload.workspace_id==workspace_id, Upload.dataset_id==dataset_id)).all()
    storage_keys.update(v.storage_key for v in versions if v.storage_key)
    storage_keys.update(u.storage_key for u in uploads if u.storage_key)

    feature_sets = db.scalars(select(FeatureSetVersion).where(FeatureSetVersion.workspace_id==workspace_id, FeatureSetVersion.dataset_id==dataset_id)).all()
    artifact_ids.update(x.artifact_id for x in feature_sets if x.artifact_id)
    seizures = db.scalars(select(Seizure).where(Seizure.workspace_id==workspace_id, Seizure.dataset_id==dataset_id)).all()
    artifact_ids.update(x.waveform_artifact_id for x in seizures if x.waveform_artifact_id)
    models = db.scalars(select(ModelVersion).where(ModelVersion.workspace_id==workspace_id, ModelVersion.dataset_id==dataset_id)).all()
    model_ids = [m.id for m in models]
    artifact_ids.update(m.artifact_id for m in models if m.artifact_id)
    predictions = db.scalars(select(Prediction).where(Prediction.workspace_id==workspace_id, Prediction.dataset_id==dataset_id)).all()
    prediction_ids = [p.id for p in predictions]
    reports = db.scalars(select(Report).where(Report.workspace_id==workspace_id)).all()
    report_ids: list[str] = []
    for report in reports:
        if report.metadata_json.get("prediction_id") in prediction_ids:
            report_ids.append(report.id)
            artifact_ids.add(report.artifact_id)
            artifact_ids.update(report.metadata_json.get("artifacts", {}).values())

    if artifact_ids:
        artifacts = db.scalars(select(Artifact).where(Artifact.workspace_id==workspace_id, Artifact.id.in_(artifact_ids))).all()
        storage_keys.update(a.storage_key for a in artifacts)

    for key in sorted(storage_keys):
        storage.delete(key)

    annotation_ids = db.scalars(select(AnnotationSet.id).where(AnnotationSet.workspace_id==workspace_id, AnnotationSet.dataset_id==dataset_id)).all()
    if prediction_ids:
        db.execute(delete(UncertaintyComponent).where(UncertaintyComponent.workspace_id==workspace_id, UncertaintyComponent.prediction_id.in_(prediction_ids)))
        db.execute(delete(ReviewDisposition).where(ReviewDisposition.workspace_id==workspace_id, ReviewDisposition.prediction_id.in_(prediction_ids)))
    if report_ids:
        db.execute(delete(Report).where(Report.workspace_id==workspace_id, Report.id.in_(report_ids)))
    db.execute(delete(Prediction).where(Prediction.workspace_id==workspace_id, Prediction.dataset_id==dataset_id))
    if model_ids:
        db.execute(delete(CalibrationVersion).where(CalibrationVersion.workspace_id==workspace_id, CalibrationVersion.model_id.in_(model_ids)))
    db.execute(delete(ModelVersion).where(ModelVersion.workspace_id==workspace_id, ModelVersion.dataset_id==dataset_id))
    if annotation_ids:
        db.execute(delete(AnnotatorDecision).where(AnnotatorDecision.workspace_id==workspace_id, AnnotatorDecision.annotation_set_id.in_(annotation_ids)))
    db.execute(delete(AnnotationSet).where(AnnotationSet.workspace_id==workspace_id, AnnotationSet.dataset_id==dataset_id))
    db.execute(delete(Channel).where(Channel.workspace_id==workspace_id, Channel.dataset_id==dataset_id))
    db.execute(delete(Seizure).where(Seizure.workspace_id==workspace_id, Seizure.dataset_id==dataset_id))
    db.execute(delete(Patient).where(Patient.workspace_id==workspace_id, Patient.dataset_id==dataset_id))
    db.execute(delete(FeatureSetVersion).where(FeatureSetVersion.workspace_id==workspace_id, FeatureSetVersion.dataset_id==dataset_id))
    db.execute(delete(AnalysisConfiguration).where(AnalysisConfiguration.workspace_id==workspace_id, AnalysisConfiguration.dataset_id==dataset_id))
    db.execute(delete(DatasetVersion).where(DatasetVersion.workspace_id==workspace_id, DatasetVersion.dataset_id==dataset_id))
    db.execute(delete(Upload).where(Upload.workspace_id==workspace_id, Upload.dataset_id==dataset_id))
    if artifact_ids:
        db.execute(delete(Artifact).where(Artifact.workspace_id==workspace_id, Artifact.id.in_(artifact_ids)))
    db.commit()
    return {"storage_objects_deleted": len(storage_keys), "artifacts_deleted": len(artifact_ids), "models_deleted": len(model_ids), "predictions_deleted": len(prediction_ids)}
