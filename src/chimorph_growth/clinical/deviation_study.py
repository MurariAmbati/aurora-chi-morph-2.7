"""Deviation-based group analysis - the modern clinical application of normative models.

Once a normative reference exists, the standard research use (Marquand et al. 2016;
Wolfers et al. 2018; Rutherford et al. 2023) is not to compare group *means* but to
map **individual deviations**: score every subject in a cohort against the reference,
then summarise (a) the group-level shift, (b) the effect size, and crucially (c) the
**extreme-deviation burden** - the fraction of subjects in the infranormal (z < -2)
and supranormal (z > +2) tails. Because deviations are individualised, this captures
*heterogeneity* a t-test on means hides: two cohorts can share a mean yet differ
sharply in how many individuals sit in the tails.

The headline demonstration on this data: the reference is trained on ABIDE
**controls**, so scoring the ABIDE **autism** group against it is exactly a
normative-deviation case-control analysis on real data - no extra cohort required.
RESEARCH USE ONLY: group deviations are descriptive, not diagnostic.
"""
from __future__ import annotations

import numpy as np


def _z_for_group(model, subjects, measure: str):
    zs = []
    for s in subjects:
        v = s.measures.get(measure)
        if v is None or not np.isfinite(v):
            continue
        sc = model.score(measure, s.age_years, s.sex, v)
        if sc is not None and np.isfinite(sc.z):
            zs.append(sc.z)
    return np.asarray(zs, float)


def deviation_study(model, cohort, measure: str, group_a: str = "asd",
                    group_b: str = "control", extreme_z: float = 2.0) -> dict:
    """Compare normative deviations of two diagnosis groups for one measure."""
    a = cohort.filter(dx_group=group_a)
    b = cohort.filter(dx_group=group_b)
    za = _z_for_group(model, a.subjects, measure)
    zb = _z_for_group(model, b.subjects, measure)
    if len(za) < 10 or len(zb) < 10:
        return {"measure": measure, "available": False}

    from scipy.stats import mannwhitneyu
    try:
        u, p = mannwhitneyu(za, zb, alternative="two-sided")
    except Exception:
        p = float("nan")
    # Cohen's d on the deviation scores
    pooled = np.sqrt(((len(za) - 1) * za.var(ddof=1) + (len(zb) - 1) * zb.var(ddof=1))
                     / (len(za) + len(zb) - 2))
    d = float((za.mean() - zb.mean()) / (pooled + 1e-12))

    def burden(z):
        return {"infranormal_frac": round(float(np.mean(z < -extreme_z)), 4),
                "supranormal_frac": round(float(np.mean(z > extreme_z)), 4)}

    return {
        "measure": measure, "available": True,
        "group_a": {"label": group_a, "n": int(len(za)), "z_mean": round(float(za.mean()), 3),
                    "z_sd": round(float(za.std()), 3), **burden(za)},
        "group_b": {"label": group_b, "n": int(len(zb)), "z_mean": round(float(zb.mean()), 3),
                    "z_sd": round(float(zb.std()), 3), **burden(zb)},
        "cohens_d": round(d, 3),
        "mannwhitney_p": float(p),
        "interpretation": ("group_a deviates "
                           + ("more positively" if za.mean() > zb.mean() else "more negatively")
                           + " from the reference than group_b"),
    }


def deviation_study_all(model, cohort, measures=None, group_a="asd", group_b="control") -> dict:
    from ..measures.pf import MEASURES
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]
    per = {m: deviation_study(model, cohort, m, group_a, group_b) for m in measures}
    sig = {m: r for m, r in per.items()
           if r.get("available") and np.isfinite(r.get("mannwhitney_p", np.nan))
           and r["mannwhitney_p"] < 0.05}
    return {"group_a": group_a, "group_b": group_b, "per_measure": per,
            "n_measures": len(measures), "n_significant_uncorrected": len(sig)}
