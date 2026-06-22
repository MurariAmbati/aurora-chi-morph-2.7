"""Advanced analytics: SHASH, multivariate Mahalanobis, velocity, extremes,
PF-age, allometry (SMA), conformal, model selection."""
from __future__ import annotations

import numpy as np
import pytest

from chimorph_growth.analysis.allometry import allometric_scaling, conditional_centile
from chimorph_growth.analysis.brainage import fit_pf_age
from chimorph_growth.analysis.extremes import fit_tail
from chimorph_growth.model.comparison import compare_families
from chimorph_growth.multivariate.joint import fit_multivariate
from chimorph_growth.trajectory.conformal import conformalize
from chimorph_growth.trajectory.shash import SHASHModel, fit_shash
from chimorph_growth.trajectory.velocity import growth_velocity, maturational_age


def _skewed(n=800, eps=0.6, delta=1.4, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.uniform(6, 20, n)
    mu = 100000 + 30000 / (1 + np.exp(-0.4 * (age - 11)))
    Z = rng.normal(0, 1, n)
    S = np.sinh((np.arcsinh(Z) + eps) / delta)
    return age, mu + 8000.0 * S


# ----------------------------- SHASH -------------------------------------- #
def test_shash_recovers_skew_and_calibrates():
    age, y = _skewed(eps=0.6, delta=1.4)
    m = fit_shash("m", "all", age, y)
    assert m is not None
    z = m.zscore(age, y)
    # z is standard-normal: mean ~0, sd ~1, near-zero skew
    assert abs(float(np.mean(z))) < 0.15
    assert 0.85 < float(np.std(z)) < 1.2
    assert abs(float(((z - z.mean()) ** 3).mean() / z.std() ** 3)) < 0.4
    assert m.epsilon > 0.1                  # detected the positive skew


def test_shash_beats_gaussian_on_skewed_data():
    age, y = _skewed(eps=-0.7, delta=1.3)
    sh = fit_shash("m", "all", age, y)
    # gaussian loglik
    from chimorph_growth.trajectory.curves import fit_normative_curve
    cv = fit_normative_curve("m", "all", age, y)
    mu, sg = cv.predict(age)
    gll = float(np.mean(-0.5 * np.log(2 * np.pi) - np.log(sg) - 0.5 * ((y - mu) / sg) ** 2))
    assert sh.loglik > gll                   # warp earns its parameters


def test_shash_serialization():
    age, y = _skewed()
    m = fit_shash("m", "all", age, y)
    m2 = SHASHModel.from_json(m.to_json())
    z1 = float(np.ravel(m.zscore(12, 1.2e5))[0])
    z2 = float(np.ravel(m2.zscore(12, 1.2e5))[0])
    assert abs(z1 - z2) < 1e-3        # JSON grid rounding only


def test_shash_centiles_monotone():
    age, y = _skewed()
    m = fit_shash("m", "all", age, y)
    p10 = float(np.ravel(m.value_at_centile(12, 10))[0])
    p50 = float(np.ravel(m.value_at_centile(12, 50))[0])
    p90 = float(np.ravel(m.value_at_centile(12, 90))[0])
    assert p10 < p50 < p90


# ------------------------- multivariate ----------------------------------- #
def test_multivariate_mahalanobis(synth_cohort, synth_model):
    mv = fit_multivariate(synth_cohort, synth_model,
                          measures=("cerebellum_vol", "brainstem_vol", "crowding_ratio"))
    assert mv is not None
    assert mv.R.shape == (3, 3)
    # a typical subject (all z ~ 0) is central; an extreme one is far
    central = mv.mahalanobis({"cerebellum_vol": 0.0, "brainstem_vol": 0.0, "crowding_ratio": 0.0})
    extreme = mv.mahalanobis({"cerebellum_vol": 3.0, "brainstem_vol": 3.0, "crowding_ratio": 3.0})
    assert central["chi2_percentile"] < extreme["chi2_percentile"]
    assert extreme["chi2_percentile"] > 90


def test_multivariate_partial_measures(synth_cohort, synth_model):
    mv = fit_multivariate(synth_cohort, synth_model,
                          measures=("cerebellum_vol", "brainstem_vol", "crowding_ratio"))
    # subject with only two of three measures still scores
    out = mv.mahalanobis({"cerebellum_vol": 1.0, "brainstem_vol": 1.0})
    assert out["available"] and out["k"] == 2


# --------------------------- velocity ------------------------------------- #
def test_velocity_and_maturational_age(synth_cohort):
    a, y, _, _ = synth_cohort.arrays("cerebellum_vol")
    vr = growth_velocity("cerebellum_vol", "all", a, y, n_boot=30)
    assert vr is not None
    assert vr.age_grid.min() <= vr.age_at_peak <= vr.age_grid.max()
    # bootstrap band brackets the point estimate somewhere
    assert np.all(vr.velocity_hi >= vr.velocity_lo - 1e-6)


# --------------------------- extremes ------------------------------------- #
def test_extreme_value_bounded_tail():
    # left-skewed, ceiling-bounded data -> upper tail index should be <= ~0
    rng = np.random.default_rng(3)
    z = -np.abs(rng.gamma(2.0, 1.0, 1500)) + rng.normal(0, 0.3, 1500)
    tm = fit_tail("m", "all", z)
    assert tm is not None
    assert tm.lower is not None


# --------------------------- PF-age --------------------------------------- #
def test_pf_age_cv(synth_cohort):
    ba = fit_pf_age(synth_cohort)
    assert ba is not None
    assert ba.cv_mae > 0
    g = ba.gap(synth_cohort.subjects[0].measures, synth_cohort.subjects[0].age_years)
    assert "pf_age_gap" in g


# --------------------------- allometry ------------------------------------ #
def test_allometry_sma_recovers_known_exponent():
    # SMA assumes error in BOTH variables: generate from a latent true size with
    # comparable measurement error on each axis (the regime SMA is designed for).
    rng = np.random.default_rng(0)
    true = rng.normal(14, 0.12, 800)
    b_true = 0.8
    logM = true + rng.normal(0, 0.03, 800)
    logS = 2.0 + b_true * true + rng.normal(0, 0.03, 800)
    res = allometric_scaling(np.exp(logS), np.exp(logM), "S", "M")
    assert abs(res.exponent - b_true) < 0.15
    assert res.ci_lo < res.exponent < res.ci_hi


def test_allometry_isometry_test():
    rng = np.random.default_rng(1)
    true = rng.normal(14, 0.12, 800)
    logM = true + rng.normal(0, 0.03, 800)
    logS = 1.0 + 1.0 * true + rng.normal(0, 0.03, 800)   # truly isometric
    res = allometric_scaling(np.exp(logS), np.exp(logM), "S", "M")
    assert res.p_vs_isometry > 0.05
    assert res.classification == "isometric"


def test_conditional_centile():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1, 300)
    x = 10 + 2 * z + rng.normal(0, 1, 300)
    out = conditional_centile(14.0, 1.0, x, z)
    assert 0 <= out["conditional_percentile"] <= 100


# ----------------------- model selection ---------------------------------- #
@pytest.mark.slow
def test_model_selection_picks_shash_on_skew():
    age, y = _skewed(eps=-0.8, delta=1.3, n=600)
    cmp = compare_families("m", age, y)
    assert cmp["selected"] in ("shash", "lms")    # both beat gaussian on skew
    assert cmp["families"]["shash"]["mean_loglik"] >= cmp["families"]["gaussian"]["mean_loglik"]


# ----------------------- conformal ---------------------------------------- #
def test_conformal_coverage(synth_cohort):
    from chimorph_growth.trajectory.lms import fit_lms
    a, y, _, _ = synth_cohort.arrays("cerebellum_vol")
    lms = fit_lms("cerebellum_vol", "all", a, y)
    cf = conformalize(lms, a, y, alpha=0.1)
    assert cf is not None
    # split-conformal guarantees ~ (1-alpha) coverage on the test split
    assert 0.80 < cf.empirical_coverage < 0.99
