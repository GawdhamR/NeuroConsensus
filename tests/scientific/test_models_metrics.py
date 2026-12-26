from __future__ import annotations

import numpy as np
import pytest

from neuroconsensus.models.elastic_net import ExpandedBinomialElasticNet
from neuroconsensus.evaluation.metrics import expert_brier, ndcg_at_k, expected_calibration_error
from neuroconsensus.evaluation.patient_cv import assert_patient_exclusive, nested_lopo_elastic_net
from neuroconsensus.evaluation.bootstrap import patient_bootstrap_ci
from neuroconsensus.evaluation.risk_coverage import risk_coverage
from neuroconsensus.uncertainty.core import OODDetector, epistemic_from_members, methodological_instability
from neuroconsensus.uncertainty.abstention import decide_abstention, AbstentionCode


def test_vote_expansion_is_exact_annotator_representation():
    X = np.array([[1.,2.],[3.,4.]])
    Xe, y = ExpandedBinomialElasticNet.expand_votes(X, np.array([2,1]), np.array([3,2]))
    assert Xe.shape == (5,2)
    assert y.tolist() == [1,1,0,1,0]
    assert np.allclose(Xe[:3], X[0]) and np.allclose(Xe[3:], X[1])


def test_expert_brier_manual():
    p=np.array([.25,.75]); k=np.array([1,2]); n=np.array([2,2])
    expected=(1*(.75**2)+1*(.25**2)+2*(.25**2))/4
    assert expert_brier(p,k,n) == pytest.approx(expected)


def test_ndcg_deterministic_ties_and_ece():
    rel=np.array([1.,.5,0.]); score=np.array([.5,.5,.1])
    a=ndcg_at_k(rel,score,3); b=ndcg_at_k(rel,score,3)
    assert a == b and 0 <= a <= 1
    assert expected_calibration_error(np.array([.1,.9]),np.array([0.,1.]),2) == pytest.approx(.1)


def test_patient_exclusive_nested_lopo():
    rng=np.random.default_rng(4)
    groups=np.repeat(['p1','p2','p3','p4'],8)
    X=rng.normal(size=(32,3)); latent=X[:,0]+rng.normal(scale=.2,size=32)
    k=np.clip(np.round(3/(1+np.exp(-latent))).astype(int),0,3); n=np.full(32,3)
    folds=nested_lopo_elastic_net(X,k,n,groups,soft=True,Cs=(.2,1.),l1_ratios=(0.,.5))
    assert len(folds)==4
    out=np.concatenate([f.probability for f in folds])
    assert np.all((out>=0)&(out<=1))
    with pytest.raises(AssertionError): assert_patient_exclusive(np.array(['p1']),np.array(['p1']))


def test_patient_bootstrap_clusters_patients():
    ids=np.array(['a','a','b','b','c','c']); vals=np.array([1,1,2,2,3,3],float)
    lo,hi=patient_bootstrap_ci(ids,vals,n_boot=500,seed=3)
    assert lo <= 2 <= hi


def test_ood_uncertainty_and_abstention_are_separate():
    rng=np.random.default_rng(0); X=rng.normal(size=(100,2))
    det=OODDetector(.95).fit(X)
    assert det.is_ood(np.array([[20.,20.]])).item()
    epi=epistemic_from_members(np.array([[.2,.5],[.4,.7],[.3,.6]]))
    meth=methodological_instability(np.array([[.2,.5],[.25,.9],[.15,.4]]))
    assert epi.shape==(2,) and meth.shape==(2,)
    d=decide_abstention(epistemic=.5,epistemic_threshold=.2,ood=True,signal_quality=.9,signal_quality_threshold=.5,instability=.1,instability_threshold=.3)
    assert d.abstain
    assert AbstentionCode.HIGH_EPISTEMIC_UNCERTAINTY in d.reasons
    assert AbstentionCode.OUT_OF_DISTRIBUTION in d.reasons


def test_risk_coverage_retains_low_uncertainty_first():
    rows=risk_coverage(np.array([.1,.5,.9]),np.array([.1,.2,.9]),coverages=(1,.67))
    assert rows[1]['risk'] < rows[0]['risk']


def test_paired_patient_bootstrap_uses_cluster_level_deltas():
    import pandas as pd
    from neuroconsensus.evaluation.ablation import paired_patient_brier_delta
    frame=pd.DataFrame({
        'patient_id':['a','a','b','b','c','c'],
        'onset_votes':[0,3,0,3,0,3],
        'n_onset_annotators':[3]*6,
    })
    better=np.array([.05,.95,.05,.95,.05,.95])
    worse=np.array([.35,.65,.35,.65,.35,.65])
    result=paired_patient_brier_delta(frame,worse,better,target='onset',n_boot=200,seed=1)
    assert result.estimate > 0 and result.ci_low > 0


def test_boosted_tree_soft_and_hard_objectives_and_single_class_guard():
    from neuroconsensus.models.boosted import SoftTargetBoostedTree
    x0=np.linspace(-2,2,40)
    X=np.column_stack([x0,np.sin(x0)])
    k=np.where(x0>0,3,0); n=np.full(40,3)
    soft=SoftTargetBoostedTree(max_iter=30,random_state=2).fit_votes(X,k,n)
    p=soft.predict_proba(X)
    assert p.shape==(40,) and np.all((p>=0)&(p<=1)) and p[-1]>p[0]
    y=(x0>0).astype(int)
    hard=SoftTargetBoostedTree(max_iter=30,random_state=2).fit_hard(X,y)
    assert hard.predict_proba(X).shape==(40,)
    with pytest.raises(ValueError):
        SoftTargetBoostedTree(max_iter=5).fit_hard(X,np.zeros(40,int))


def test_patient_bootstrap_ensemble_resamples_patients_not_rows():
    from neuroconsensus.models.ensemble import PatientBootstrapEnsemble
    rng=np.random.default_rng(12)
    patients=np.repeat(np.array(['a','b','c','d']),6)
    X=rng.normal(size=(24,2))
    latent=X[:,0]+0.4*X[:,1]
    k=np.clip(np.round(3/(1+np.exp(-latent))).astype(int),0,3); n=np.full(24,3)
    predictions,samples=PatientBootstrapEnsemble(n_members=6,seed=5).fit_predict(X,k,n,patients,X[:3])
    assert predictions.shape[1]==3 and predictions.shape[0]>=2
    assert all(len(draw)==4 for draw in samples)
    assert all(set(draw)<=set(patients) for draw in samples)


def test_cross_seizure_consensus_and_probability_metrics():
    from neuroconsensus.evaluation.consensus import cross_seizure_consensus
    from neuroconsensus.evaluation.metrics import discrimination_metrics, patient_macro_expert_brier, probability_metrics
    rows=[
        {'contact':'A','onset_probability':.9,'spread_probability':.5,'preprocessing_stability':.8},
        {'contact':'A','onset_probability':.7,'spread_probability':.6,'preprocessing_stability':.6},
        {'contact':'B','onset_probability':.2,'spread_probability':.8,'preprocessing_stability':.9},
    ]
    out=cross_seizure_consensus(rows)
    assert out[0]['contact']=='A' and out[0]['seizures_observed']==2
    assert out[0]['onset_variability']>0 and out[1]['onset_variability']==0
    y=np.array([0,0,1,1]); p=np.array([.1,.3,.7,.9])
    assert discrimination_metrics(y,p)['auroc']==pytest.approx(1.0)
    pm=probability_metrics(y,p)
    assert pm['brier']<.1 and pm['log_loss']>0 and pm['ece_10']>=0
    macro=patient_macro_expert_brier(np.array(['a','a','b','b']),p,np.array([0,0,3,3]),np.full(4,3))
    assert macro<.1
    assert np.isnan(discrimination_metrics(np.zeros(4,int),p)['auroc'])
