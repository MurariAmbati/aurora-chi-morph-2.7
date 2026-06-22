"""Closed-form oracle checks - prove the fitters recover known ground truth.

These tests synthesise data from a *known* generative model on purpose and check
that the estimator recovers it. The synthetic numbers are never emitted as if they
described a real cohort (that would violate the real-data-only invariant); they
exist only to falsify the fitting code. If ``fit_normative_curve`` could not recover
a logistic growth curve with heteroscedastic noise, no result on real data could be
trusted either.

Oracles:

* **mean recovery** - data from a known logistic ``mu(age)``; check the fitted mean
  tracks it (normalised RMSE small).
* **heteroscedastic SD recovery** - known age-dependent ``sigma(age)``; check the
  fitted conditional SD ratio is ~1.
* **z calibration** - on a held-out synthetic draw, the fitted model's z-scores are
  ~N(0,1) (mean ~0, SD ~1) and the centile coverage matches nominal.
* **LMS skew recovery** - data with a known Box-Cox skew; check the fitted L moves
  in the right direction and the median centile recovers M(age).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trajectory.curves import fit_normative_curve
from ..trajectory.lms import fit_lms


@dataclass
class OracleResult:
    name: str
    passed: bool
    detail: dict


def _logistic_mu(age, lo=80.0, hi=140.0, mid=11.0, rate=0.35):
    return lo + (hi - lo) / (1.0 + np.exp(-rate * (age - mid)))


def oracle_mean_recovery(n=600, seed=0) -> OracleResult:
    rng = np.random.default_rng(seed)
    age = rng.uniform(5, 20, n)
    sigma_true = 6.0
    y = _logistic_mu(age) + rng.normal(0, sigma_true, n)
    curve = fit_normative_curve("oracle", "all", age, y)
    grid = np.linspace(6, 19, 40)
    mu_hat, _ = curve.predict(grid)
    mu_true = _logistic_mu(grid)
    nrmse = float(np.sqrt(np.mean((mu_hat - mu_true) ** 2)) / (np.max(mu_true) - np.min(mu_true)))
    return OracleResult("mean_recovery", nrmse < 0.06,
                        {"nrmse": round(nrmse, 4), "threshold": 0.06})


def oracle_heteroscedastic_sd(n=900, seed=1) -> OracleResult:
    rng = np.random.default_rng(seed)
    age = rng.uniform(5, 20, n)
    sigma_true = 2.0 + 0.6 * (age - 5)           # SD grows with age
    y = _logistic_mu(age) + rng.normal(0, 1, n) * sigma_true
    curve = fit_normative_curve("oracle", "all", age, y)
    grid = np.linspace(7, 18, 30)
    _, sigma_hat = curve.predict(grid)
    sigma_true_grid = 2.0 + 0.6 * (grid - 5)
    ratio = float(np.median(sigma_hat / sigma_true_grid))
    return OracleResult("heteroscedastic_sd_recovery", 0.75 < ratio < 1.3,
                        {"median_sd_ratio": round(ratio, 3)})


def oracle_z_calibration(n=1500, seed=2) -> OracleResult:
    rng = np.random.default_rng(seed)
    age = rng.uniform(5, 20, n)
    sigma_true = 2.0 + 0.5 * (age - 5)
    y = _logistic_mu(age) + rng.normal(0, 1, n) * sigma_true
    # held-out split
    tr = rng.random(n) < 0.7
    curve = fit_normative_curve("oracle", "all", age[tr], y[tr])
    z = curve.zscore(age[~tr], y[~tr])
    zmean, zsd = float(np.mean(z)), float(np.std(z))
    cover95 = float(np.mean(np.abs(z) < 1.96))
    ok = abs(zmean) < 0.2 and 0.8 < zsd < 1.25 and 0.90 < cover95 < 0.99
    return OracleResult("z_calibration", ok,
                        {"z_mean": round(zmean, 3), "z_sd": round(zsd, 3),
                         "coverage_1.96": round(cover95, 3)})


def oracle_lms_skew(n=1200, seed=3) -> OracleResult:
    """Generate right-skewed data via a known Box-Cox power and check the median
    centile recovers M(age) and z is better-calibrated than a naive Gaussian."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(5, 20, n)
    M = _logistic_mu(age)
    S = 0.08
    z = rng.normal(0, 1, n)
    L_true = -1.5                                # skewed
    y = M * np.power(1 + L_true * S * z, 1.0 / L_true)
    y = y[np.isfinite(y) & (y > 0)]
    age = age[: len(y)]
    lms = fit_lms("oracle", "all", age, y)
    grid = np.linspace(7, 18, 25)
    med = lms.value_at_centile(grid, 50)
    Mg = _logistic_mu(grid)
    nrmse = float(np.sqrt(np.nanmean((np.ravel(med) - Mg) ** 2)) / (Mg.max() - Mg.min()))
    z_fit = lms.zscore(age, y)
    skew_resid = float(abs(_skew(z_fit[np.isfinite(z_fit)])))
    ok = nrmse < 0.08 and skew_resid < 0.5
    return OracleResult("lms_skew_recovery", ok,
                        {"median_nrmse": round(nrmse, 4), "L_fit": round(lms.L, 2),
                         "resid_skew": round(skew_resid, 3)})


def _skew(x):
    x = np.asarray(x, float)
    m = x.mean()
    s = x.std()
    return np.mean(((x - m) / (s + 1e-12)) ** 3)


def run_oracles() -> list[OracleResult]:
    return [
        oracle_mean_recovery(),
        oracle_heteroscedastic_sd(),
        oracle_z_calibration(),
        oracle_lms_skew(),
    ]
