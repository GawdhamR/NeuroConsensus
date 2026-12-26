from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import neuroconsensus.evaluation.sensitivity as sensitivity
from neuroconsensus.evaluation.sensitivity import SensitivityVariant
from neuroconsensus.pipeline.extract_bids import ExtractionConfig


def _frame(offset: float=0.0) -> pd.DataFrame:
    return pd.DataFrame({
        'patient_id':['p1','p1','p2'],
        'seizure_id':['s1','s1','s2'],
        'electrode_id':['A','B','A'],
        'x':[offset,offset,offset],
    })


def test_sensitivity_merges_outer_predictions_and_records_failed_variant(monkeypatch):
    variants=(
        SensitivityVariant('v1',ExtractionConfig(name='v1')),
        SensitivityVariant('v2',ExtractionConfig(name='v2')),
        SensitivityVariant('bad',ExtractionConfig(name='bad')),
    )
    def fake_extract(root, *, config):
        if config.name=='bad': raise RuntimeError('deliberate configuration failure')
        return _frame(), SimpleNamespace()
    def fake_train(frame, **kwargs):
        base=np.array([.1,.5,.9])
        if kwargs['preprocessing_version']=='v2': base=base+np.array([.1,-.1,-.2])
        return SimpleNamespace(outer_probability=base)
    monkeypatch.setattr(sensitivity,'extract_bids_feature_table',fake_extract)
    monkeypatch.setattr(sensitivity,'train_study_model',fake_train)
    merged,summary=sensitivity.run_preprocessing_sensitivity('/unused',variants=variants)
    assert summary['completed_configurations']==['v1','v2']
    assert summary['failed_configurations'][0]['configuration']=='bad'
    assert len(merged)==3 and (merged['methodological_instability']>0).all()
    assert summary['max_methodological_instability']>=summary['mean_methodological_instability']


def test_sensitivity_requires_two_estimable_configurations(monkeypatch):
    variant=(SensitivityVariant('only',ExtractionConfig(name='only')),)
    monkeypatch.setattr(sensitivity,'extract_bids_feature_table',lambda *a,**k: (_frame(),SimpleNamespace()))
    monkeypatch.setattr(sensitivity,'train_study_model',lambda *a,**k: SimpleNamespace(outer_probability=np.array([.1,.2,.3])))
    with pytest.raises(ValueError,match='fewer than two'):
        sensitivity.run_preprocessing_sensitivity('/unused',variants=variant)
