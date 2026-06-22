"""Conformal prediction intervals + bootstrap uncertainty on the reference curves.

Two distinct uncertainties matter for a normative model, and we quantify both:

1. **Where will a new subject fall?** Split-conformal prediction turns the model's
   normative z into a **finite-sample, distribution-free** prediction interval: the
   ``(1-alpha)`` empirical quantile of the calibration-set conformity scores ``|z|``
   gives a multiplier ``q`` such that ``mu(age) +/- q*sigma(age)`` covers a new subject
   with probability at least ``1-alpha`` - regardless of whether the SHASH/LMS fit is
   exactly right (it only needs exchangeability). We report the realised coverage on a
   held-out test split as a check.

2. **How uncertain is the reference curve itself?** Bootstrapping subjects and
   refitting yields a confidence band on each centile curve - the epistemic
   uncertainty of the P3...P97 lines given a finite reference sample.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lms import fit_lms


@dataclass
class ConformalResult:
    measure: str
    sex: str
    alpha: float
    q: float                    # conformity multiplier on sigma-equivalent scale
    empirical_coverage: float
    n_cal: int
    n_test: int

    def to_json(self) -> dict:
        return {"measure": self.measure, "sex": self.sex, "alpha": self.alpha,
                "q": round(self.q, 4), "target_coverage": round(1 - self.alpha, 3),
                "empirical_coverage": round(self.empirical_coverage, 4),
                "n_cal": self.n_cal, "n_test": self.n_test}


def conformalize(model, age, y, alpha: float = 0.1, seed: int = 0) -> ConformalResult | None:
    """Split-conformal on a fitted per-measure model that exposes ``zscore`` and
    ``value_at_centile``. Conformity score = |z|."""
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 60:
        return None
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(age))
    half = len(perm) // 2
    cal, test = perm[:half], perm[half:]
    z_cal = np.abs(np.ravel(model.zscore(age[cal], y[cal])))
    z_cal = z_cal[np.isfinite(z_cal)]
    if len(z_cal) < 20:
        return None
    # finite-sample-adjusted conformal quantile
    level = min((1 - alpha) * (1 + 1 / len(z_cal)), 1.0)
    q = float(np.quantile(z_cal, level))
    z_test = np.abs(np.ravel(model.zscore(age[test], y[test])))
    cover = float(np.mean(z_test <= q))
    return ConformalResult(getattr(model, "measure", "?"), getattr(model, "sex", "all"),
                           alpha, q, cover, len(cal), len(test))


@dataclass
class CentileBand:
    measure: str
    sex: str
    centile: float
    age_grid: np.ndarray
    median: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    n_boot: int

    def to_json(self) -> dict:
        return {"measure": self.measure, "sex": self.sex, "centile": self.centile,
                "n_boot": self.n_boot,
                "age_grid": [round(float(a), 3) for a in self.age_grid],
                "median": [round(float(v), 6) for v in self.median],
                "lo": [round(float(v), 6) for v in self.lo],
                "hi": [round(float(v), 6) for v in self.hi]}


def bootstrap_centile_band(measure: str, sex, age, y, centile: float = 50,
                           n_boot: int = 200, seed: int = 0, level: float = 0.90) -> CentileBand | None:
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y) & (y > 0)
    age, y = age[ok], y[ok]
    if len(age) < 40:
        return None
    base = fit_lms(measure, str(sex), age, y)
    if base is None:
        return None
    grid = base.age_grid
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(age), len(age))
        m = fit_lms(measure, str(sex), age[idx], y[idx])
        if m is None:
            continue
        curves.append(np.interp(grid, m.age_grid, np.ravel(m.value_at_centile(m.age_grid, centile))))
    if len(curves) < 10:
        return None
    C = np.vstack(curves)
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return CentileBand(
        measure=measure, sex=str(sex), centile=centile, age_grid=grid,
        median=np.ravel(base.value_at_centile(grid, centile)),
        lo=np.percentile(C, lo_q, axis=0), hi=np.percentile(C, hi_q, axis=0),
        n_boot=len(curves),
    )
