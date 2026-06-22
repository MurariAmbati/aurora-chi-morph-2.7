"""Mixed-effects variance components + ComBat-style harmonisation."""
from __future__ import annotations

import numpy as np

from chimorph_growth.measures.harmonize import fit_combat
from chimorph_growth.trajectory.mixedlm import _anova_components, fit_mixedlm


def test_anova_components_recover_known_variance():
    rng = np.random.default_rng(0)
    # 40 sites (enough that the realised between-site SD ~ the population SD = 3),
    # within-site SD = 1.
    site_means = rng.normal(0, 3.0, 40)
    resid, site = [], []
    for i, mu in enumerate(site_means):
        xs = mu + rng.normal(0, 1.0, 150)
        resid.extend(xs)
        site.extend([f"S{i}"] * 150)
    tau2, sigma2 = _anova_components(np.array(resid), np.array(site, object))
    # recovers the SD of the realised site offsets and the within SD
    assert 2.3 < tau2 ** 0.5 < 3.7         # ~3
    assert 0.9 < sigma2 ** 0.5 < 1.1       # ~1


def test_mixedlm_detects_site_and_sex(synth_cohort):
    a, y, site, sx = synth_cohort.arrays("cerebellum_vol")
    m = fit_mixedlm("cerebellum_vol", a, y, site, sx)
    assert m is not None
    assert m.icc > 0.0                      # real site offset present in fixture
    assert np.isfinite(m.site_var) and m.site_var > 0
    # fixture made males larger -> non-zero sex effect
    assert abs(m.sex_effect) > 500


def test_combat_removes_site_offset():
    rng = np.random.default_rng(1)
    n = 300
    age = rng.uniform(6, 20, n)
    sex = np.where(rng.random(n) < 0.5, "M", "F")
    site = np.array([["A", "B", "C"][i % 3] for i in range(n)], object)
    offset = {"A": 0.0, "B": 5000.0, "C": -4000.0}
    y = 100000 + 1000 * age + np.array([offset[s] for s in site]) + rng.normal(0, 3000, n)
    model, harmonised = fit_combat("cerebellum_vol", age, y, site, sex)
    # after harmonisation the between-site spread of residuals shrinks
    def site_spread(vals):
        bio = np.polyval(np.polyfit(age, vals, 1), age)
        r = vals - bio
        return np.std([r[site == s].mean() for s in ("A", "B", "C")])
    assert site_spread(harmonised) < 0.5 * site_spread(y)
