"""LMS (Cole-Green) skew-aware centile model.

The LMS method is the standard behind WHO/CDC growth charts. At each age the
distribution of a measure is summarised by three smooth functions:

* ``M(age)`` - the median,
* ``S(age)`` - the coefficient of variation (relative spread),
* ``L(age)`` - a Box-Cox power that absorbs skewness.

Given those, the centile value for normal-equivalent deviate ``z`` is::

    C(age, z) = M (1 + L S z)^(1/L)          (L != 0)
    C(age, z) = M exp(S z)                    (L  = 0)

and inversely the z-score (hence percentile) of a measurement ``y`` is::

    z = ((y/M)^L - 1) / (L S)                 (L != 0)
    z =  ln(y/M) / S                          (L  = 0)

This implementation estimates an age-varying ``M`` and ``S`` and a single global
``L`` chosen to minimise the residual skewness of ``z`` (a robust "constant-L"
LMS). Constant-L is a deliberate simplification appropriate to these sample sizes;
it still captures the dominant departure from normality that a plain Gaussian
z-score would miss. The choice is recorded so it is auditable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STANDARD_CENTILES = (3, 10, 25, 50, 75, 90, 97)


def _weighted_median(val, w):
    order = np.argsort(val)
    v, ww = val[order], w[order]
    cw = np.cumsum(ww)
    if cw[-1] <= 0:
        return float(np.median(val))
    return float(np.interp(0.5 * cw[-1], cw, v))


def _kernel_smooth(age, val, grid, bw, stat="mean"):
    out = np.empty_like(grid, dtype=float)
    for i, a in enumerate(grid):
        w = np.exp(-0.5 * ((age - a) / bw) ** 2)
        wsum = w.sum()
        if wsum < 1e-9:
            out[i] = np.nan
            continue
        m = np.dot(w, val) / wsum
        if stat == "mean":
            out[i] = m
        elif stat == "median":
            # Cole's LMS M is the MEDIAN; the weighted median is robust to the
            # occasional outlier that a weighted mean would chase.
            out[i] = _weighted_median(val, w)
        elif stat == "sd":
            var = np.dot(w, (val - m) ** 2) / wsum
            out[i] = np.sqrt(max(var, 0.0))
    if np.any(~np.isfinite(out)):
        good = np.isfinite(out)
        out = np.interp(grid, grid[good], out[good])
    return out


def _grid(age, step=0.1):
    lo, hi = float(age.min()), float(age.max())
    n = max(int(round((hi - lo) / step)) + 1, 2)
    return np.linspace(lo, hi, n)


def _transform(y, M, L):
    """Box-Cox-on-ratio transform t = ((y/M)^L - 1)/L (L!=0) or ln(y/M)."""
    r = y / M
    if abs(L) < 1e-6:
        return np.log(r)
    return (np.power(r, L) - 1.0) / L


@dataclass
class LMSModel:
    measure: str
    sex: str
    n: int
    L: float
    age_grid: np.ndarray
    M_grid: np.ndarray
    S_grid: np.ndarray
    age_lo: float
    age_hi: float

    def _MS(self, age):
        age = np.atleast_1d(np.asarray(age, float))
        M = np.interp(age, self.age_grid, self.M_grid)
        S = np.interp(age, self.age_grid, self.S_grid)
        return M, S

    def zscore(self, age, y):
        M, S = self._MS(age)
        y = np.atleast_1d(np.asarray(y, float))
        L = self.L
        if abs(L) < 1e-6:
            z = np.log(y / M) / S
        else:
            z = (np.power(y / M, L) - 1.0) / (L * S)
        return z

    def percentile(self, age, y):
        from scipy.stats import norm
        return 100.0 * norm.cdf(self.zscore(age, y))

    def value_at_centile(self, age, centile):
        from scipy.stats import norm
        z = float(norm.ppf(centile / 100.0))
        M, S = self._MS(age)
        L = self.L
        if abs(L) < 1e-6:
            return M * np.exp(S * z)
        base = 1.0 + L * S * z
        base = np.where(base <= 0, np.nan, base)   # outside valid Box-Cox support
        return M * np.power(base, 1.0 / L)

    def centile_curves(self, centiles=STANDARD_CENTILES) -> dict:
        return {int(c): [float(v) for v in self.value_at_centile(self.age_grid, c)]
                for c in centiles}

    def in_support(self, age, margin=1.0) -> bool:
        return self.age_lo - margin <= float(age) <= self.age_hi + margin

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "n": self.n, "L": self.L,
            "age_lo": self.age_lo, "age_hi": self.age_hi,
            "age_grid": [round(float(x), 3) for x in self.age_grid],
            "M_grid": [round(float(x), 6) for x in self.M_grid],
            "S_grid": [round(float(x), 8) for x in self.S_grid],
        }

    @classmethod
    def from_json(cls, d: dict) -> LMSModel:
        return cls(
            measure=d["measure"], sex=d["sex"], n=int(d["n"]), L=float(d["L"]),
            age_grid=np.asarray(d["age_grid"], float), M_grid=np.asarray(d["M_grid"], float),
            S_grid=np.asarray(d["S_grid"], float),
            age_lo=float(d["age_lo"]), age_hi=float(d["age_hi"]),
        )


def fit_lms(measure: str, sex: str, age, y, l_grid=None) -> LMSModel | None:
    """Fit a constant-L LMS model. None if < 12 finite points."""
    from scipy.stats import skew

    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y) & (y > 0)
    age, y = age[ok], y[ok]
    if len(age) < 12:
        return None
    order = np.argsort(age)
    age, y = age[order], y[order]
    grid = _grid(age)
    span = float(age.max() - age.min()) or 1.0
    bw = max(span / 6.0, 0.75)

    # M(age): smoothed MEDIAN (Cole's LMS M is the median; robust to outliers).
    M_grid = _kernel_smooth(age, y, grid, bw, "median")
    M_at = np.interp(age, grid, M_grid)

    if l_grid is None:
        l_grid = np.linspace(-2.0, 2.0, 41)
    # Collect (|skew(z)|, L, S_grid) for every admissible L, then pick the most
    # parsimonious L (closest to the identity-ish L=1) among those within a small
    # tolerance of the minimum skewness. This stops a near-flat objective from
    # pinning L to a grid boundary when the data are roughly symmetric.
    cands = []
    for L in l_grid:
        t = _transform(y, M_at, L)
        if not np.all(np.isfinite(t)):
            continue
        S_t = _kernel_smooth(age, t, grid, bw, "sd")
        S_at = np.interp(age, grid, S_t)
        S_at = np.where(S_at < 1e-9, np.nan, S_at)
        z = t / S_at
        if not np.all(np.isfinite(z)):
            continue
        cands.append((abs(float(skew(z))), float(L), S_t))
    best = None
    if cands:
        min_skew = min(c[0] for c in cands)
        near = [c for c in cands if c[0] <= min_skew + 0.05]
        best = min(near, key=lambda c: abs(c[1] - 1.0))
    if best is None:
        # degenerate: fall back to log (L=0)
        L = 0.0
        t = _transform(y, M_at, L)
        S_grid = _kernel_smooth(age, t, grid, bw, "sd")
    else:
        _, L, S_grid = best

    # S(age) in LMS is CV of y; express the transformed-SD as relative spread.
    # For L=0, S of ln(y/M) IS the CV directly; for L!=0 the transformed SD already
    # plays the role of S in the centile formula, so store it as-is.
    S_grid = np.maximum(S_grid, 1e-6)
    return LMSModel(
        measure=measure, sex=sex, n=int(len(age)), L=float(L),
        age_grid=grid, M_grid=M_grid, S_grid=S_grid,
        age_lo=float(age.min()), age_hi=float(age.max()),
    )
