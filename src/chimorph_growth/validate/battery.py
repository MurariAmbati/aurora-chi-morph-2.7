"""Validation battery - one call that exercises the whole model honestly.

Combines four families of check:

* **oracles** - closed-form recovery (the fitters are correct in principle),
* **calibration** - held-out centile coverage on the real cohort,
* **cross-validation** - k-fold predictive R^2 and leave-site-out transfer, and
* **method agreement** - LMS vs quantile-regression centiles agree (the centiles are
  not an artefact of the Box-Cox assumption) and do not cross (monotone).

The battery returns a structured verdict; the CLI/report render it. Nothing here
inflates a pass: calibration and CV run on real ABIDE data, and a measure that
fails to calibrate is reported failing, not quietly dropped.
"""
from __future__ import annotations

import numpy as np

from ..trajectory.lms import fit_lms
from ..trajectory.quantile import fit_quantile_centiles
from .calibration import calibrate_centiles
from .crossval import kfold_r2, leave_site_out
from .oracles import run_oracles


def method_agreement(measure: str, age, y) -> dict | None:
    """LMS vs quantile-regression centile agreement + monotonicity."""
    lms = fit_lms(measure, "all", age, y)
    qc = fit_quantile_centiles(measure, "all", age, y)
    if lms is None or qc is None:
        return None
    grid = qc.age_grid
    rel = []
    for c in (10, 50, 90):
        a = np.ravel(lms.value_at_centile(grid, c))
        b = np.ravel(qc.value_at_centile(grid, c))
        denom = np.median(np.abs(b)) or 1.0
        rel.append(float(np.median(np.abs(a - b)) / denom))
    # monotonicity: P10 < P50 < P90 everywhere
    p10 = np.ravel(lms.value_at_centile(grid, 10))
    p50 = np.ravel(lms.value_at_centile(grid, 50))
    p90 = np.ravel(lms.value_at_centile(grid, 90))
    monotone = bool(np.all(p10 <= p50 + 1e-9) and np.all(p50 <= p90 + 1e-9))
    med_rel = float(np.median(rel))
    return {"median_rel_discrepancy": round(med_rel, 4),
            "per_centile_rel": [round(r, 4) for r in rel],
            "monotone": monotone, "passed": med_rel < 0.08 and monotone}


def run_battery(cohort, measures: list[str] | None = None) -> dict:
    from ..measures.pf import MEASURES
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]

    oracles = [r.__dict__ for r in run_oracles()]
    oracle_pass = all(r["passed"] for r in oracles)

    per_measure = {}
    for m in measures:
        a, y, site, sx = cohort.arrays(m)
        cal = calibrate_centiles(m, a, y)
        kf = kfold_r2(m, a, y)
        lso = leave_site_out(m, a, y, site)
        agree = method_agreement(m, a, y)
        per_measure[m] = {
            "n": int(len(a)),
            "calibration": cal.to_json() if cal else None,
            "kfold": kf.to_json() if kf else None,
            "leave_site_out": lso.to_json() if lso else None,
            "method_agreement": agree,
        }

    cals = [v["calibration"]["passed"] for v in per_measure.values() if v["calibration"]]
    agrees = [v["method_agreement"]["passed"] for v in per_measure.values() if v["method_agreement"]]
    return {
        "oracles": {"results": oracles, "all_passed": oracle_pass},
        "per_measure": per_measure,
        "summary": {
            "n_measures": len(measures),
            "oracles_passed": oracle_pass,
            "calibration_pass_rate": round(float(np.mean(cals)), 3) if cals else None,
            "agreement_pass_rate": round(float(np.mean(agrees)), 3) if agrees else None,
        },
    }
