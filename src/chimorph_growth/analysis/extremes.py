"""Extreme-value tail modelling for reliable far-out centiles.

The clinically interesting normative statements live in the **tails** ("this is the
99th-percentile value for age"), and that is exactly where empirical centiles and a
Gaussian/LMS extrapolation are least reliable - there are few subjects out there.
Extreme-value theory provides the right tool: the **peaks-over-threshold** model fits
a **generalized Pareto distribution (GPD)** to the exceedances of the normative
z-scores above a high threshold, giving principled extreme quantiles and a **tail
index** ``xi``:

* ``xi > 0`` - heavy tail (no finite bound);
* ``xi = 0`` - exponential tail (Gaussian-like);
* ``xi < 0`` - **bounded** tail, i.e. there is a finite maximum the measure
  approaches (very relevant for crowding ratio, which cannot exceed 1).

We fit both tails of the z-distribution, report ``xi`` and the GPD-based extreme
centiles, and compare them to the Gaussian extrapolation so the user can see where
the naive tail is over- or under-stating risk.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TailFit:
    side: str                 # "upper" | "lower"
    threshold_z: float
    xi: float                 # GPD shape (tail index)
    beta: float               # GPD scale
    n_exceed: int
    n_total: int

    def quantile_z(self, p: float) -> float:
        """Return the z at upper-tail probability p (e.g. p=0.99 -> 99th centile z).
        For the lower tail, p is the lower-tail probability and the returned z is
        negative."""
        if self.side == "upper":
            pu = self.n_exceed / self.n_total
            tailprob = 1.0 - p
            if tailprob <= 0:
                return float("inf")
            if abs(self.xi) < 1e-6:
                z = self.threshold_z + self.beta * np.log(pu / tailprob)
            else:
                z = self.threshold_z + (self.beta / self.xi) * ((pu / tailprob) ** self.xi - 1.0)
            return float(z)
        else:
            pl = self.n_exceed / self.n_total
            tailprob = p
            if tailprob <= 0:
                return float("-inf")
            if abs(self.xi) < 1e-6:
                e = self.beta * np.log(pl / tailprob)
            else:
                e = (self.beta / self.xi) * ((pl / tailprob) ** self.xi - 1.0)
            return float(self.threshold_z - e)

    def to_json(self) -> dict:
        return {"side": self.side, "threshold_z": round(self.threshold_z, 3),
                "xi": round(self.xi, 4), "beta": round(self.beta, 4),
                "n_exceed": self.n_exceed, "n_total": self.n_total}


@dataclass
class TailModel:
    measure: str
    sex: str
    upper: TailFit | None
    lower: TailFit | None

    def extreme_value(self, model, age: float, centile: float):
        """GPD-corrected value at an extreme centile, using the per-measure model's
        mu/sigma mapping back from z."""
        p = centile / 100.0
        if p >= 0.5 and self.upper is not None:
            z = self.upper.quantile_z(p)
        elif p < 0.5 and self.lower is not None:
            z = self.lower.quantile_z(p)
        else:
            from scipy.stats import norm
            z = float(norm.ppf(np.clip(p, 1e-6, 1 - 1e-6)))
        return _value_from_z(model, age, z)

    def tail_index(self) -> dict:
        return {"upper_xi": self.upper.xi if self.upper else None,
                "lower_xi": self.lower.xi if self.lower else None}

    def to_json(self) -> dict:
        return {"measure": self.measure, "sex": self.sex,
                "upper": self.upper.to_json() if self.upper else None,
                "lower": self.lower.to_json() if self.lower else None}


def _value_from_z(model, age, z):
    from scipy.stats import norm
    centile = float(norm.cdf(z) * 100.0)
    return float(np.ravel(model.value_at_centile(age, centile))[0])


def _fit_gpd(exceed: np.ndarray):
    from scipy.stats import genpareto
    try:
        xi, _, beta = genpareto.fit(exceed, floc=0.0)
        if not (np.isfinite(xi) and np.isfinite(beta) and beta > 0):
            return None
        return float(xi), float(beta)
    except Exception:
        return None


def fit_tail(measure: str, sex: str, z: np.ndarray, q: float = 0.90) -> TailModel | None:
    """Fit GPD to both tails of the normative z-scores. ``q`` sets the threshold
    quantile (default 90th percentile of |z|)."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if len(z) < 80:
        return None
    n = len(z)
    upper = lower = None
    u = float(np.quantile(z, q))
    ex_u = z[z > u] - u
    if len(ex_u) >= 10:
        fit = _fit_gpd(ex_u)
        if fit:
            upper = TailFit("upper", u, fit[0], fit[1], len(ex_u), n)
    lo = float(np.quantile(z, 1 - q))
    ex_l = lo - z[z < lo]
    if len(ex_l) >= 10:
        fit = _fit_gpd(ex_l)
        if fit:
            lower = TailFit("lower", lo, fit[0], fit[1], len(ex_l), n)
    if upper is None and lower is None:
        return None
    return TailModel(measure=measure, sex=sex, upper=upper, lower=lower)
