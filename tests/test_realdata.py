"""Real-data integration tests (skipped automatically when ABIDE is not on disk).

These exercise the full path on the genuine ABIDE FreeSurfer cohort: building the
subject table, fitting the normative model, and scoring a real subject. They are
the tests that confirm the tool works on real data, not just on fixtures.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.realdata


def test_real_cohort_shape(real_cohort):
    s = real_cohort.summary()
    assert s["n"] > 100
    assert s["n_sites"] >= 5
    assert s["age_min"] >= 5 and s["age_max"] <= 23
    for m in ("cerebellum_vol", "brainstem_vol", "crowding_ratio"):
        assert m in s["measures"]


def test_real_values_plausible(real_cohort):
    _, cer, _, _ = real_cohort.arrays("cerebellum_vol")
    # cerebellum ~ 100-180 cc in this age range
    assert 80000 < np.median(cer) < 180000
    _, cr, _, _ = real_cohort.arrays("crowding_ratio")
    assert np.all((cr > 0.9) & (cr <= 1.0))


def test_real_fit_and_score(real_cohort):
    from chimorph_growth.model.normative import fit_normative_model
    model = fit_normative_model(real_cohort, fit_quantile=False)
    model.meta["n_subjects"] = len(real_cohort)
    subj = real_cohort.subjects[len(real_cohort) // 2]
    sc = model.score("cerebellum_vol", subj.age_years, subj.sex,
                     subj.measures["cerebellum_vol"])
    assert sc is not None
    assert 0 <= sc.percentile <= 100
    assert "percentile" in sc.statement()


def test_real_mixedlm_site_effect(real_cohort):
    from chimorph_growth.trajectory.mixedlm import fit_mixedlm
    a, y, site, sx = real_cohort.arrays("brainstem_vol")
    m = fit_mixedlm("brainstem_vol", a, y, site, sx)
    assert m is not None
    # brain-stem is the most scanner-sensitive PF measure in ABIDE
    assert m.icc > 0.0
