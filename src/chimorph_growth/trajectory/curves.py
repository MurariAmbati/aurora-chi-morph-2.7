"""Mean + conditional-variance normative curve (the backbone of every z-score).

A normative growth model needs two smooth functions of age:

* ``mu(age)``   - the conditional mean trajectory, and
* ``sigma(age)`` - the conditional *population* standard deviation at that age.

The z-score of a subject is ``(y - mu(age)) / sigma(age)``. Note ``sigma`` is the
spread of the population, NOT the epistemic uncertainty of the mean curve - those
are different objects and conflating them is the classic normative-modelling bug.
We fit ``mu`` by Gaussian-process regression (RBF + white noise) when there is
enough data and fall back to a penalised polynomial when there is not; we then fit
``sigma`` by smoothing the squared residuals (heteroscedastic), so the band widens
or narrows with age as the real data demand.

Both functions are materialised on a dense age grid so a saved curve is
self-contained and reproducible without refitting or carrying sklearn objects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_FLOOR_FRAC = 0.02   # sigma floor as a fraction of |mu| to avoid divide-by-tiny


@dataclass
class NormativeCurve:
    measure: str
    sex: str
    method: str
    n: int
    age_grid: np.ndarray
    mu_grid: np.ndarray
    sigma_grid: np.ndarray          # conditional population SD
    mu_se_grid: np.ndarray          # epistemic SE of the mean curve (for CI on mu)
    age_train: np.ndarray
    age_lo: float
    age_hi: float

    # -- prediction ------------------------------------------------------- #
    def predict(self, age):
        age = np.atleast_1d(np.asarray(age, float))
        mu = np.interp(age, self.age_grid, self.mu_grid)
        sigma = np.interp(age, self.age_grid, self.sigma_grid)
        return mu, sigma

    def mean_se(self, age):
        age = np.atleast_1d(np.asarray(age, float))
        return np.interp(age, self.age_grid, self.mu_se_grid)

    def zscore(self, age, y):
        mu, sigma = self.predict(age)
        y = np.atleast_1d(np.asarray(y, float))
        return (y - mu) / np.maximum(sigma, 1e-12)

    def percentile(self, age, y):
        from scipy.stats import norm
        return 100.0 * norm.cdf(self.zscore(age, y))

    def value_at_centile(self, age, centile):
        from scipy.stats import norm
        z = float(norm.ppf(centile / 100.0))
        mu, sigma = self.predict(age)
        return mu + z * sigma

    def in_support(self, age, margin: float = 1.0) -> bool:
        return self.age_lo - margin <= float(age) <= self.age_hi + margin

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "method": self.method, "n": self.n,
            "age_lo": self.age_lo, "age_hi": self.age_hi,
            "age_grid": _r(self.age_grid, 3), "mu_grid": _r(self.mu_grid, 6),
            "sigma_grid": _r(self.sigma_grid, 6), "mu_se_grid": _r(self.mu_se_grid, 6),
            "age_train": _r(self.age_train, 3),
        }

    @classmethod
    def from_json(cls, d: dict) -> NormativeCurve:
        return cls(
            measure=d["measure"], sex=d["sex"], method=d["method"], n=int(d["n"]),
            age_grid=np.asarray(d["age_grid"], float), mu_grid=np.asarray(d["mu_grid"], float),
            sigma_grid=np.asarray(d["sigma_grid"], float),
            mu_se_grid=np.asarray(d["mu_se_grid"], float),
            age_train=np.asarray(d["age_train"], float),
            age_lo=float(d["age_lo"]), age_hi=float(d["age_hi"]),
        )


def _r(a, nd):
    return [round(float(x), nd) for x in np.asarray(a, float)]


def _grid(age: np.ndarray, step: float = 0.1, pad: float = 0.0) -> np.ndarray:
    lo, hi = float(age.min()) - pad, float(age.max()) + pad
    n = max(int(round((hi - lo) / step)) + 1, 2)
    return np.linspace(lo, hi, n)


def _fit_mu_gp(age, y):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    span = float(age.max() - age.min()) or 1.0
    # normalize_y=True standardises y to ~unit variance, so the kernel constants
    # live in *normalised* output space (signal + noise ~ 1) - independent of the
    # measure's magnitude. This makes the GP robust for tiny-variance measures
    # (crowding ratio ~0.99) and huge ones (volumes ~1e5) alike. We regularise
    # toward smooth, near-flat fits: a generous RBF length-scale lower bound and a
    # substantial white-noise floor stop the mean chasing noise when age carries
    # little signal (cerebellum/crowding past ~age 6 are nearly age-invariant),
    # which keeps held-out R^2 from going negative while leaving real growth
    # (brain-stem) intact.
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(length_scale=max(span / 2.5, 1.5), length_scale_bounds=(span / 8, span * 4))
              + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-3, 10.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=2, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(age.reshape(-1, 1), y)
    grid = _grid(age)
    mu, mu_se = gp.predict(grid.reshape(-1, 1), return_std=True)
    return grid, mu, mu_se, "gpr"


def _fit_mu_poly(age, y):
    deg = int(min(3, max(1, len(age) // 8)))
    coef = np.polyfit(age, y, deg)
    p = np.poly1d(coef)
    grid = _grid(age)
    mu = p(grid)
    # crude epistemic SE: residual sd inflated near the edges
    resid_sd = float(np.std(y - p(age), ddof=1)) if len(age) > deg + 1 else float(np.std(y) + 1e-6)
    span = float(age.max() - age.min()) or 1.0
    edge = np.clip(np.abs(grid - age.mean()) / (span / 2 + 1e-9), 0, 2)
    mu_se = resid_sd / np.sqrt(len(age)) * (1.0 + edge)
    return grid, mu, mu_se, f"poly{deg}"


def _fit_sigma(age, resid, grid, mu_grid):
    """Heteroscedastic conditional SD by smoothing squared residuals.

    A local kernel-weighted RMS of the residuals over age, with bandwidth scaled to
    the data span and a floor to keep z-scores well-behaved."""
    span = float(age.max() - age.min()) or 1.0
    bw = max(span / 6.0, 0.75)
    r2 = resid**2
    sig = np.empty_like(grid)
    for i, a in enumerate(grid):
        w = np.exp(-0.5 * ((age - a) / bw) ** 2)
        wsum = w.sum()
        sig[i] = np.sqrt(np.dot(w, r2) / wsum) if wsum > 1e-9 else np.sqrt(r2.mean())
    floor = _FLOOR_FRAC * np.abs(mu_grid)
    return np.maximum(sig, np.maximum(floor, 1e-9))


def _subsample_for_gp(age, y, cap):
    """Evenly thin (by age order) to ``cap`` points for the GP mean fit. GPR is
    O(n^3); a few hundred age-spread points give the same smooth mean, and the full
    sample is still used for the conditional-SD estimate."""
    if len(age) <= cap:
        return age, y
    idx = np.linspace(0, len(age) - 1, cap).round().astype(int)
    idx = np.unique(idx)
    return age[idx], y[idx]


def fit_normative_curve(measure: str, sex: str, age, y, min_gp: int = 25,
                        max_gp_n: int = 400) -> NormativeCurve | None:
    """Fit mu(age) + sigma(age) for one (measure, sex). None if < 8 finite points."""
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 8:
        return None
    order = np.argsort(age)
    age, y = age[order], y[order]
    try:
        if len(age) >= min_gp:
            ga, gy = _subsample_for_gp(age, y, max_gp_n)
            grid, mu_grid, mu_se, method = _fit_mu_gp(ga, gy)
        else:
            grid, mu_grid, mu_se, method = _fit_mu_poly(age, y)
    except Exception:
        grid, mu_grid, mu_se, method = _fit_mu_poly(age, y)
    mu_at_train = np.interp(age, grid, mu_grid)
    sigma_grid = _fit_sigma(age, y - mu_at_train, grid, mu_grid)
    return NormativeCurve(
        measure=measure, sex=sex, method=method, n=int(len(age)),
        age_grid=grid, mu_grid=mu_grid, sigma_grid=sigma_grid, mu_se_grid=mu_se,
        age_train=age, age_lo=float(age.min()), age_hi=float(age.max()),
    )
