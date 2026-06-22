"""Advanced-analytics orchestrators (cohort-level and subject-level).

Bundles the deep methods into two entry points used by the CLI ``analyze`` command
and the API:

* ``measure_analytics`` - for one measure: growth velocity (+peak), extreme-value tail
  index, distribution-family model selection, and allometric scaling vs eTIV.
* ``subject_analytics`` - for one subject: the CMSS vector, the integrated Mahalanobis
  multivariate deviation (+co-deviation modes), the PF-age gap, and per-measure
  maturational age.
"""
from __future__ import annotations

import numpy as np

from ..measures.pf import MEASURES
from .allometry import allometric_scaling
from .extremes import fit_tail


def measure_analytics(cohort, model, measure: str, velocity_boot: int = 80,
                      do_compare: bool = True) -> dict:
    from ..trajectory.velocity import growth_velocity
    a, y, site, sx = cohort.arrays(measure)
    out: dict = {"measure": measure, "n": int(len(a))}

    vr = growth_velocity(measure, "all", a, y, n_boot=velocity_boot)
    if vr:
        out["velocity"] = {
            "peak_velocity": round(vr.peak_velocity, 4), "age_at_peak": round(vr.age_at_peak, 2),
            "velocity_at_8": round(vr.velocity_at(8), 4), "velocity_at_16": round(vr.velocity_at(16), 4),
            "n_boot": vr.n_boot,
        }

    cell = model.cells.get((measure, "all"))
    ref = (cell.shash or cell.lms or cell.curve) if cell else None
    if ref is not None:
        z = np.ravel(ref.zscore(a, y))
        tm = fit_tail(measure, "all", z)
        if tm:
            out["extreme_value"] = {
                "tail_index": tm.tail_index(),
                "p99_model": round(float(np.ravel(ref.value_at_centile(12, 99))[0]), 6),
                "p99_gpd": round(tm.extreme_value(ref, 12, 99), 6),
                "p1_model": round(float(np.ravel(ref.value_at_centile(12, 1))[0]), 6),
                "p1_gpd": round(tm.extreme_value(ref, 12, 1), 6),
            }

    # allometry vs eTIV when available
    et = np.array([s.measures.get("etiv", np.nan) for s in cohort.subjects], float)
    mv = np.array([s.measures.get(measure, np.nan) for s in cohort.subjects], float)
    mask = np.isfinite(et) & np.isfinite(mv) & (et > 0) & (mv > 0)
    # allometry is meaningful only for absolute volumes vs eTIV - not for ratios or
    # already-eTIV-normalised fractions.
    _NO_ALLOMETRY = ("etiv", "cerebellum_frac", "pf_contents_frac", "crowding_ratio")
    if mask.sum() >= 20 and measure not in _NO_ALLOMETRY:
        al = allometric_scaling(mv[mask], et[mask], measure, "eTIV")
        if al:
            out["allometry"] = al.to_json()

    if do_compare:
        from ..model.comparison import compare_families
        out["model_selection"] = compare_families(measure, a, y)
    return out


def cohort_analytics(cohort, model, measures=None, velocity_boot: int = 80,
                     do_compare: bool = False, progress=None) -> dict:
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]
    per = {}
    for i, m in enumerate(measures):
        per[m] = measure_analytics(cohort, model, m, velocity_boot=velocity_boot,
                                   do_compare=do_compare)
        if progress:
            progress(i + 1, len(measures), m)
    global_out = {}
    if model.extras.get("multivariate"):
        from ..multivariate.joint import MultivariateNormative
        mv = MultivariateNormative.from_json(model.extras["multivariate"])
        from .. import multivariate as _mv
        global_out["multivariate_modes"] = _mv.deviation_modes(mv)
        global_out["multivariate_measures"] = mv.measures
    if model.extras.get("pf_age"):
        ba = model.extras["pf_age"]
        global_out["pf_age"] = {"cv_mae": ba["cv_mae"], "cv_r2": ba["cv_r2"],
                                "features": ba["features"]}
    return {"per_measure": per, "global": global_out}


def subject_analytics(model, age: float, sex: str, measures: dict) -> dict:
    from ..trajectory.velocity import maturational_age
    cm = model.cmss("subject", age, sex, measures)
    out = {"cmss": cm.to_json(), "mahalanobis": model.mahalanobis(cm),
           "pf_age": model.pf_age(measures, age)}
    mat = {}
    for m, v in measures.items():
        cell = model.cells.get((m, model._band_for(m, sex)))
        ref = (cell.lms or cell.curve) if cell else None
        if ref is not None:
            ma = maturational_age(ref, v)
            if ma is not None:
                mat[m] = round(ma, 2)
    out["maturational_age"] = mat
    return out
