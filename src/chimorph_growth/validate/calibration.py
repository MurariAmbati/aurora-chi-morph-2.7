"""Centile calibration on held-out real data.

A centile curve is only meaningful if it is *calibrated*: about 10% of held-out
subjects should fall below the fitted 10th centile, about 90% below the 90th, and
so on. This module splits the real cohort, fits the centiles on the training half,
and measures the empirical coverage on the test half. The summary statistic is the
mean absolute deviation between observed and nominal coverage (lower is better);
a well-calibrated model sits near zero.

This is the test that separates a real normative model from a plausible-looking
curve: it is run on the actual ABIDE data, not on a simulation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trajectory.lms import STANDARD_CENTILES, fit_lms


@dataclass
class CalibrationResult:
    measure: str
    sex: str
    n_train: int
    n_test: int
    nominal: list
    observed: list
    mean_abs_dev: float
    passed: bool

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex,
            "n_train": self.n_train, "n_test": self.n_test,
            "nominal": self.nominal, "observed": self.observed,
            "mean_abs_dev": self.mean_abs_dev, "passed": self.passed,
        }


def calibrate_centiles(measure: str, age, y, sex: str = "all",
                       centiles=STANDARD_CENTILES, test_frac: float = 0.3,
                       seed: int = 0, tol: float = 0.06) -> CalibrationResult | None:
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y) & (y > 0)
    age, y = age[ok], y[ok]
    if len(age) < 60:
        return None
    rng = np.random.default_rng(seed)
    test = rng.random(len(age)) < test_frac
    train = ~test
    if train.sum() < 40 or test.sum() < 20:
        return None
    model = fit_lms(measure, sex, age[train], y[train])
    if model is None:
        return None
    nominal, observed = [], []
    for c in centiles:
        pc = np.ravel(model.value_at_centile(age[test], c))
        frac_below = float(np.mean(y[test] < pc))
        nominal.append(c / 100.0)
        observed.append(round(frac_below, 4))
    mad = float(np.mean(np.abs(np.array(observed) - np.array(nominal))))
    return CalibrationResult(measure, sex, int(train.sum()), int(test.sum()),
                             [round(x, 3) for x in nominal], observed,
                             round(mad, 4), mad < tol)
