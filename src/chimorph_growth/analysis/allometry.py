"""Allometric scaling and conditional centiles.

**Allometry.** Posterior-fossa structures scale with overall head size. The
log-log relationship ``log(structure) = a + b*log(eTIV)`` estimates the **allometric
exponent** ``b``, with a test against **isometry** (``b = 1``, proportional scaling):
``b < 1`` = hypo-allometric, ``b > 1`` = hyper-allometric.

We estimate ``b`` by **standardised (reduced) major axis** regression (SMA/RMA), not
OLS. This is the correct allometric estimator: both variables carry measurement error,
and OLS-on-y systematically **attenuates** the slope toward zero (regression dilution),
which would spuriously inflate "hypo-allometry". SMA minimises perpendicular-in-scaled-
space residuals; ``b_SMA = sign(r) * sd(log S) / sd(log M)``. The isometry test is the
exact major-axis slope test (Clarke 1980 / Warton 2006): under ``H0: b = 1`` the scores
``U = y - x`` and ``V = y + x`` are uncorrelated, tested by their Pearson correlation.

**Conditional centiles.** Sometimes the right reference is *conditional*: the
percentile of crowding **given** head size, or of cerebellum **given** brain-stem.
We regress the measure on the conditioning covariate(s), then place the subject's
residual on a normal-equivalent centile of the residual distribution - a partialled
percentile that removes the covariate's effect.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AllometryResult:
    structure: str
    size: str
    exponent: float
    ci_lo: float
    ci_hi: float
    intercept: float
    r2: float
    n: int
    p_vs_isometry: float
    classification: str

    def to_json(self) -> dict:
        return {
            "structure": self.structure, "size": self.size, "n": self.n,
            "allometric_exponent": round(self.exponent, 4),
            "ci95": [round(self.ci_lo, 4), round(self.ci_hi, 4)],
            "intercept": round(self.intercept, 4), "r2": round(self.r2, 4),
            "p_vs_isometry": self.p_vs_isometry, "classification": self.classification,
        }


def allometric_scaling(structure_vals, size_vals, structure: str = "structure",
                       size: str = "eTIV") -> AllometryResult | None:
    s = np.asarray(structure_vals, float)
    m = np.asarray(size_vals, float)
    ok = np.isfinite(s) & np.isfinite(m) & (s > 0) & (m > 0)
    s, m = s[ok], m[ok]
    if len(s) < 20:
        return None
    x = np.log(m)
    y = np.log(s)
    n = len(x)
    from scipy.stats import pearsonr
    from scipy.stats import t as tdist
    r, _ = pearsonr(x, y)
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    b = float(np.sign(r) * sy / (sx + 1e-12))           # SMA / RMA slope
    intercept = float(y.mean() - b * x.mean())
    dof = n - 2
    # SMA slope CI (Warton 2006): B = t^2 (1-r^2)/(n-2)
    tcrit = float(tdist.ppf(0.975, dof))
    B = (tcrit**2) * (1 - r**2) / dof
    ci_lo = b * (np.sqrt(B + 1) - np.sqrt(B))
    ci_hi = b * (np.sqrt(B + 1) + np.sqrt(B))
    # exact major-axis isometry test (H0: b=1): U=y-x, V=y+x uncorrelated
    U, V = y - x, y + x
    ruv, _ = pearsonr(U, V)
    tstat = ruv * np.sqrt(dof / max(1 - ruv**2, 1e-12))
    p_iso = float(2 * tdist.sf(abs(tstat), dof))
    r2 = float(r**2)
    if r2 < 0.1:
        cls = "no scaling relationship (r^2 low)"
    elif p_iso > 0.05:
        cls = "isometric"
    else:
        cls = "hypo-allometric" if b < 1 else "hyper-allometric"
    return AllometryResult(structure, size, b, float(ci_lo), float(ci_hi), intercept, r2, n,
                           round(p_iso, 5), cls)


def conditional_centile(value: float, cond_value: float,
                        measure_vals, cond_vals) -> dict | None:
    """Percentile of ``value`` for the given conditioning value, after regressing out
    the conditioning covariate (linear partialling on the reference sample)."""
    m = np.asarray(measure_vals, float)
    c = np.asarray(cond_vals, float)
    ok = np.isfinite(m) & np.isfinite(c)
    m, c = m[ok], c[ok]
    if len(m) < 30:
        return None
    X = np.column_stack([np.ones(len(c)), c])
    beta, *_ = np.linalg.lstsq(X, m, rcond=None)
    resid = m - X @ beta
    sd = float(np.std(resid, ddof=2)) or 1.0
    pred = float(beta[0] + beta[1] * cond_value)
    r = (value - pred) / sd
    from scipy.stats import norm
    return {"conditional_z": round(r, 3),
            "conditional_percentile": round(float(norm.cdf(r) * 100), 2),
            "expected_value": round(pred, 4), "residual_sd": round(sd, 4)}
