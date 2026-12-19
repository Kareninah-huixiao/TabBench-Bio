"""Endpoint and specimen checks independent of the supplementary workbooks."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from tabbench_bio.bio.loaders.clinical.aml import _fimm_samples, _fit_curves
from tabbench_bio.bio.loaders.clinical.icc import _capped_survival


def test_capped_time_includes_censoring_at_the_boundary_and_all_observed_deaths():
    months = pd.Series([547 * 12 / 365, 548 * 12 / 365, 18, 12, 21, 18])
    died = pd.Series([False, False, False, True, True, True])
    assert _capped_survival(months, died).to_dict() == {1: 18, 2: 18, 3: 12, 4: 18, 5: 18}
    with pytest.raises(AssertionError):
        _capped_survival(months, died.iloc[::-1])
    with pytest.raises(AssertionError):
        _capped_survival(months.mask(months.eq(12), 0), died)


def test_probit_recovers_log_micromolar_ic50_and_preserves_assay_bounds():
    log_doses = np.arange(-3, 2)
    values = pd.DataFrame(
        [100 * ndtr(-0.25 - log_doses), np.full(5, -2), np.full(5, 110)],
        columns=10.0**log_doses,
        index=["measured", "low", "high"],
    )
    scores = _fit_curves(values)
    assert scores.index.equals(values.index)
    np.testing.assert_allclose(scores, [-0.25, -3, 1], atol=1e-6)
    with pytest.raises(AssertionError, match="Incomplete"):
        _fit_curves(values.mask(values.eq(-2)))


def test_fimm_checks_specimen_evidence_before_resolving_serial_samples():
    ids = pd.Series(
        ["AML_001_03", "AML_001_01", "AML_001_02", "AML_002_01", "AML_003_01", "AML_004_01"]
    )
    assay = pd.DataFrame({"Sample_ID": ids})
    medium = assay.assign(Patient_ID=ids.str[:-3], Medium="CM")
    clinical = assay.assign(Patient_ID="FPM_" + ids.str[:-3], DSRT="available")
    clinical["RNA-seq"] = "available"
    clinical.loc[1, "RNA-seq"] = "unavailable"
    clinical.loc[4, "DSRT"] = "unavailable"
    libraries = assay.assign(Library="Scriptseq")
    # Sample 002 lacks matching summary data, 004 lacks an RNA count column.
    summary = ids.drop(3)
    counts = ids.drop(5)
    kept = _fimm_samples(assay, summary, clinical, medium, libraries, counts)
    assert kept.index.tolist() == ["AML_001_02"]
    medium.loc[2, "Patient_ID"] = "AML_002"
    with pytest.raises(AssertionError):
        _fimm_samples(assay, summary, clinical, medium, libraries, counts)
