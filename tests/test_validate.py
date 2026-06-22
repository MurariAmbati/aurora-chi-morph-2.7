"""Validation: closed-form oracles + centile calibration + method agreement."""
from __future__ import annotations

import numpy as np
import pytest

from chimorph_growth.validate.battery import method_agreement
from chimorph_growth.validate.calibration import calibrate_centiles
from chimorph_growth.validate.crossval import kfold_r2
from chimorph_growth.validate.oracles import (
    oracle_heteroscedastic_sd,
    oracle_lms_skew,
    oracle_mean_recovery,
    oracle_z_calibration,
)


def test_oracle_mean_recovery():
    assert oracle_mean_recovery().passed


def test_oracle_heteroscedastic_sd():
    assert oracle_heteroscedastic_sd().passed


@pytest.mark.slow
def test_oracle_z_calibration():
    assert oracle_z_calibration().passed


@pytest.mark.slow
def test_oracle_lms_skew():
    assert oracle_lms_skew().passed


def test_calibration_on_synthetic(synth_cohort):
    a, y, site, sx = synth_cohort.arrays("cerebellum_vol")
    cal = calibrate_centiles("cerebellum_vol", a, y, tol=0.10)
    assert cal is not None
    assert cal.passed
    # observed coverage is monotone increasing across centiles
    assert all(x <= y_ + 1e-9 for x, y_ in zip(cal.observed, cal.observed[1:]))


def test_method_agreement(synth_cohort):
    a, y, site, sx = synth_cohort.arrays("cerebellum_vol")
    ag = method_agreement("cerebellum_vol", a, y)
    assert ag is not None
    assert ag["monotone"]
    assert ag["median_rel_discrepancy"] < 0.1


def test_kfold_r2_runs(synth_cohort):
    a, y, site, sx = synth_cohort.arrays("cerebellum_vol")
    cv = kfold_r2("cerebellum_vol", a, y)
    assert cv is not None
    assert cv.r2 > 0.3       # synthetic has a real age signal
