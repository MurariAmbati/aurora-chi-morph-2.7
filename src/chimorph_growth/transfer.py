"""Transfer / adaptation of a normative model to a new, unseen site (HBR-style).

The central problem in deploying a normative reference clinically is that a **new
scanner** was not in the training data, so its raw z-scores are biased (the site
random effect is unknown). The modern solution - hierarchical Bayesian regression
**transfer learning** (Kia et al. 2021; Bayer et al. 2022; Fraza et al. non-Gaussian
HBR 2024) - re-estimates only the site-specific random-effect parameters from a small
calibration sample of that site, leaving the population fixed effects intact.

This module implements the same idea at the level of the fitted normative deviation.
For a new site we observe that the calibration subjects' raw z-scores have

    mean  = gamma   (additive site offset)
    sd    = delta   (multiplicative site scale)

instead of (0, 1). We estimate ``gamma, delta`` with **empirical-Bayes shrinkage**
toward the population prior (0, 1) - so a handful of samples nudge, rather than
overfit, the adaptation - and correct a new subject's z by

    z_adapted = (z_raw - gamma) / delta.

``leave_site_out_transfer`` validates the method on the real multi-site cohort:
hold a site out, adapt with k samples, and show the held-out z-calibration improve.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SiteAdaptation:
    measure: str
    sex_band: str
    site: str
    gamma: float                 # additive offset (z units)
    delta: float                 # scale (z units)
    n_calib: int
    prior_strength: float
    raw_z_mean: float
    raw_z_sd: float

    def apply(self, z_raw):
        z = np.atleast_1d(np.asarray(z_raw, float))
        return (z - self.gamma) / (self.delta if self.delta > 1e-6 else 1.0)

    def to_json(self) -> dict:
        return {"measure": self.measure, "sex_band": self.sex_band, "site": self.site,
                "gamma": round(self.gamma, 4), "delta": round(self.delta, 4),
                "n_calib": self.n_calib, "prior_strength": self.prior_strength,
                "raw_z_mean": round(self.raw_z_mean, 3), "raw_z_sd": round(self.raw_z_sd, 3)}


@dataclass
class TransferModel:
    """A bundle of per-(measure, site) adaptations for one new site cohort."""
    site: str
    adaptations: dict = field(default_factory=dict)   # measure -> SiteAdaptation

    def adapted_z(self, model, measure: str, sex: str, age: float, value: float):
        f = lambda x: float(np.ravel(x)[0])  # noqa: E731
        band = model._band_for(measure, sex)
        cell = model.cells.get((measure, band))
        ref = (cell.shash or cell.lms or cell.curve) if cell else None
        if ref is None:
            return None
        z_raw = f(ref.zscore(age, value))
        ad = self.adaptations.get(measure)
        z_adj = float(ad.apply(z_raw)[0]) if ad else z_raw
        from scipy.stats import norm
        return {"z_raw": round(z_raw, 3), "z_adapted": round(z_adj, 3),
                "percentile_adapted": round(float(norm.cdf(z_adj) * 100), 2),
                "adapted": ad is not None}

    def to_json(self) -> dict:
        return {"site": self.site,
                "adaptations": {m: a.to_json() for m, a in self.adaptations.items()}}


def _primary_ref(model, measure, sex):
    band = model._band_for(measure, sex)
    cell = model.cells.get((measure, band))
    return (cell.shash or cell.lms or cell.curve) if cell else None, band


def adapt_to_site(model, measure: str, sex: str, cal_age, cal_value, site: str = "new_site",
                  prior_strength: float = 10.0) -> SiteAdaptation | None:
    """Estimate the EB-shrunk site offset/scale for a new site from calibration data."""
    ref, band = _primary_ref(model, measure, sex)
    if ref is None:
        return None
    cal_age = np.asarray(cal_age, float)
    cal_value = np.asarray(cal_value, float)
    ok = np.isfinite(cal_age) & np.isfinite(cal_value)
    cal_age, cal_value = cal_age[ok], cal_value[ok]
    if len(cal_age) < 3:
        return None
    z = np.ravel(ref.zscore(cal_age, cal_value))
    z = z[np.isfinite(z)]
    if len(z) < 3:
        return None
    raw_mean, raw_sd = float(np.mean(z)), float(np.std(z, ddof=1) or 1.0)
    n = len(z)
    w = n / (n + prior_strength)                 # EB weight toward prior (0, 1)
    gamma = w * raw_mean
    delta = w * raw_sd + (1 - w) * 1.0
    return SiteAdaptation(measure=measure, sex_band=band, site=site, gamma=gamma,
                          delta=max(delta, 0.3), n_calib=n, prior_strength=prior_strength,
                          raw_z_mean=raw_mean, raw_z_sd=raw_sd)


def build_transfer_model(model, cohort, site: str, measures=None,
                         prior_strength: float = 10.0) -> TransferModel:
    """Adapt every measure to a new-site cohort (all subjects used as calibration)."""
    from .measures.pf import MEASURES
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]
    tm = TransferModel(site=site)
    for m in measures:
        a, y, _, _ = cohort.arrays(m)
        ad = adapt_to_site(model, m, "all", a, y, site=site, prior_strength=prior_strength)
        if ad:
            tm.adaptations[m] = ad
    return tm


def leave_site_out_transfer(model_fit_fn, cohort, measure: str, k_calib: int = 20,
                            min_test: int = 15, seed: int = 0) -> dict:
    """Validate transfer on real multi-site data.

    For each site: refit the reference on all OTHER sites, take ``k_calib`` random
    calibration subjects from the held-out site to estimate the adaptation, then
    compare the held-out test z-calibration (mean, sd) BEFORE and AFTER adaptation.
    A good adaptation pulls the held-out z-mean toward 0 and z-sd toward 1.
    """
    rng = np.random.default_rng(seed)
    sites = [s for s in cohort.sites() if len(cohort.filter(sites={s})) >= k_calib + min_test]
    rows = []
    for s in sites:
        held = cohort.filter(sites={s})
        rest = cohort.filter(sites={x for x in cohort.sites() if x != s})
        model = model_fit_fn(rest)
        ref, _ = _primary_ref(model, measure, "all")
        if ref is None:
            continue
        a, y, _, _ = held.arrays(measure)
        if len(a) < k_calib + min_test:
            continue
        idx = rng.permutation(len(a))
        cal, test = idx[:k_calib], idx[k_calib:]
        z_before = np.ravel(ref.zscore(a[test], y[test]))
        ad = adapt_to_site(model, measure, "all", a[cal], y[cal], site=s)
        z_after = ad.apply(z_before) if ad else z_before
        rows.append({
            "site": s, "n_test": int(len(test)),
            "z_mean_before": round(float(np.mean(z_before)), 3),
            "z_sd_before": round(float(np.std(z_before)), 3),
            "z_mean_after": round(float(np.mean(z_after)), 3),
            "z_sd_after": round(float(np.std(z_after)), 3),
        })
    if not rows:
        return {"measure": measure, "sites": [], "summary": None}
    mb = float(np.mean([abs(r["z_mean_before"]) for r in rows]))
    ma = float(np.mean([abs(r["z_mean_after"]) for r in rows]))
    return {
        "measure": measure, "n_sites": len(rows), "per_site": rows,
        "summary": {"mean_abs_z_offset_before": round(mb, 3),
                    "mean_abs_z_offset_after": round(ma, 3),
                    "improved": ma < mb},
    }
