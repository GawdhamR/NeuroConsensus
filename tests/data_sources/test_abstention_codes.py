from neuroconsensus.uncertainty.abstention import AbstentionCode


def test_r1_abstention_vocabulary_is_complete():
    required = {
        "NO_VALIDATED_MODEL", "MODEL_SCHEMA_MISMATCH", "UNSUPPORTED_SAMPLING_FREQUENCY",
        "MISSING_REQUIRED_FREQUENCY_BAND", "POOR_SIGNAL_QUALITY", "INSUFFICIENT_BASELINE",
        "INSUFFICIENT_USABLE_CHANNELS", "MISSING_UEO", "MISSING_REQUIRED_METADATA",
        "HIGH_EPISTEMIC_UNCERTAINTY", "OUT_OF_DISTRIBUTION", "PREPROCESSING_INSTABILITY",
        "NON_ESTIMABLE_FOLD", "UNKNOWN_COORDINATE_SPACE", "DATASET_INTEGRITY_FAILURE",
    }
    assert required <= {x.value for x in AbstentionCode}
