from __future__ import annotations

import math
import numpy as np
import pytest

from neuroconsensus.labels.core import binary_entropy, derive_vote_labels
from neuroconsensus.features.time_domain import line_length, rms, hjorth, zero_crossing_rate
from neuroconsensus.features.spectral import high_gamma_available, spectral_features
from neuroconsensus.preprocessing.core import baseline_z, bipolar_reference, common_average_reference, extract_window
from neuroconsensus.preprocessing.artifacts import valid_baseline_windows
from neuroconsensus.preprocessing.montage import longitudinal_bipolar_pairs


def test_vote_soft_majority_entropy_and_tie():
    x = derive_vote_labels(2, 3)
    assert x.soft == pytest.approx(2/3)
    assert x.majority is True
    assert x.entropy_bits == pytest.approx(binary_entropy(2/3))
    tie = derive_vote_labels(2, 4)
    assert tie.soft == 0.5 and tie.majority is False and tie.entropy_bits == 1.0


def test_vote_validation():
    with pytest.raises(ValueError): derive_vote_labels(4, 3)
    with pytest.raises(ValueError): derive_vote_labels(0, 0)


def test_time_features_small_known_examples():
    x = np.array([0., 1., 0., -1., 0.])
    assert line_length(x) == 4.0
    assert rms(x) == pytest.approx(math.sqrt(2/5))
    assert 0 <= zero_crossing_rate(x) <= 1
    activity, mobility, complexity = hjorth(x)
    assert activity > 0 and mobility > 0 and complexity >= 0


def test_high_gamma_sampling_gate_and_psd():
    assert not high_gamma_available(128, 100)
    assert high_gamma_available(256, 100)
    sf = 256
    t = np.arange(sf * 2) / sf
    x = np.sin(2*np.pi*40*t)
    f = spectral_features(x, sf, lowpass_hz=100)
    assert f['low_gamma_available'] is True
    assert f['high_gamma_available'] is True
    assert f['low_gamma_power'] > f['delta_power']


def test_referencing_and_window_strictness():
    data = np.array([[1.,2.,3.,4.],[.5,1.,1.5,2.]])
    assert np.allclose(bipolar_reference(data, [(0,1)]), [[.5,1.,1.5,2.]])
    car = common_average_reference(data)
    assert np.allclose(car.mean(axis=0), 0)
    assert extract_window(data, 1, 2, -1, 1).shape == (2,2)
    with pytest.raises(ValueError): extract_window(data, 1, 0, -1, 1)


def test_baseline_z_supports_small_physical_scales():
    b = np.array([1.0e-10, 1.1e-10, 0.9e-10, 1.2e-10])
    z = baseline_z(1.3e-10, b)
    assert np.isfinite(z) and z > 0


def test_artifact_rejection_and_minimum_windows():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(25, 50))
    w[0] *= 1000
    keep = valid_baseline_windows(w, mad_multiplier=8, min_windows=20)
    assert not keep[0] and keep.sum() >= 20
    with pytest.raises(ValueError): valid_baseline_windows(np.zeros((25,50)), min_windows=20)


def test_bipolar_pairing_never_crosses_shafts_or_gaps():
    pairs = longitudinal_bipolar_pairs(['A1','A2','A4','B1','B2','GRID1'])
    assert ('A1-A2','A1','A2') in pairs
    assert ('B1-B2','B1','B2') in pairs
    assert not any(x[0] == 'A2-A4' for x in pairs)
    assert not any('A4-B1' == x[0] for x in pairs)
    referential = longitudinal_bipolar_pairs(['EEG LG 01-Ref','EEG LG 02-Ref','EEG LG 04-Ref','EEG LF 01-Ref','EEG LF 02-Ref'])
    assert ('EEG LG 01-Ref-EEG LG 02-Ref','EEG LG 01-Ref','EEG LG 02-Ref') in referential
    assert ('EEG LF 01-Ref-EEG LF 02-Ref','EEG LF 01-Ref','EEG LF 02-Ref') in referential
    assert not any('LG 02-Ref-EEG LG 04' in x[0] for x in referential)


def test_temporal_threshold_is_explicitly_training_derived():
    from neuroconsensus.features.temporal import TrainingDerivedAbnormalityThreshold
    model=TrainingDerivedAbnormalityThreshold(.9).fit([np.array([0.,1.,2.]),np.array([0.,1.,3.])])
    threshold=model.threshold_
    result=model.transform(np.array([0.,1.,4.]),np.array([0.,.5,1.]))
    assert threshold is not None and result['time_to_threshold']==pytest.approx(1.0)
    fresh=TrainingDerivedAbnormalityThreshold(.9)
    with pytest.raises(RuntimeError): fresh.transform(np.array([0.,1.]),np.array([0.,1.]))


def test_geometry_and_network_features_numerical_sanity():
    from neuroconsensus.features.geometry import pairwise_distances_mm, adjacency_from_distance
    from neuroconsensus.features.network import amplitude_envelope_correlation, phase_locking_value, node_strength
    coords=np.array([[0.,0.,0.],[3.,4.,0.],[30.,0.,0.]])
    d=pairwise_distances_mm(coords)
    assert d[0,1]==pytest.approx(5.0) and adjacency_from_distance(coords,max_distance_mm=6)[0,1]==1
    t=np.linspace(0,1,256,endpoint=False)
    data=np.vstack([np.sin(2*np.pi*8*t),np.sin(2*np.pi*8*t+.1),np.sin(2*np.pi*20*t)])
    aec=amplitude_envelope_correlation(data); plv=phase_locking_value(data)
    assert aec.shape==(3,3) and plv.shape==(3,3)
    assert np.isfinite(node_strength(aec)).all() and plv[0,1] > plv[0,2]


def test_temporal_feature_branches_activation_order_and_threshold_state():
    import numpy as np
    import pytest
    from neuroconsensus.features.temporal import temporal_features, activation_order, TrainingDerivedAbnormalityThreshold
    t=np.array([0.,1.,2.,3.]); v=np.array([0.,.2,.4,.6])
    f=temporal_features(v,t,threshold=.3)
    assert f['time_to_threshold']==2.0 and f['abnormal_duration']==2.0 and f['rate_of_increase']>0
    missing=temporal_features(v,t,threshold=2.)
    assert np.isnan(missing['time_to_threshold']) and missing['abnormal_duration']==0
    assert activation_order(np.array([2.,np.nan,1.])).tolist()==[2,-1,1]
    gate=TrainingDerivedAbnormalityThreshold(.75)
    with pytest.raises(RuntimeError): gate.transform(v,t)
    gate.fit([np.array([0.,1.]),np.array([2.,3.])])
    assert gate.threshold_ is not None and gate.transform(v,t)['maximum_baseline_deviation']==.6
    with pytest.raises(ValueError): TrainingDerivedAbnormalityThreshold(.2)
    with pytest.raises(ValueError): TrainingDerivedAbnormalityThreshold(.8).fit([np.array([np.nan])])
