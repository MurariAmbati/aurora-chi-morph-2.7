"""SHASH (sinh-arcsinh) warped distributional normative model.

This is the modern normative-modelling workhorse (the warped-likelihood model
behind PCNtoolkit and the Bethlehem et al. brain-charts), and it strictly
generalises the constant-L LMS arm: instead of a single Box-Cox power it models
the age-conditional distribution with a four-parameter **sinh-arcsinh** family that
captures the **mean, variance, skew AND kurtosis** of the data and is fit by
**maximum likelihood**, not moment matching.

A measurement ``y`` at age is mapped to a standard-normal deviate by

    S = (y - mu(age)) / sigma(age)
    z = sinh( delta * asinh(S) - epsilon )            ~ N(0, 1)

where ``mu(age)`` and ``log sigma(age)`` are natural-cubic-spline functions of age,
``epsilon`` controls skew and ``delta > 0`` controls tail weight (kurtosis). With
``epsilon = 0, delta = 1`` it reduces to a Gaussian normative model, so it never
does worse than the Gaussian curve; the extra two parameters only buy a better fit
where the data are genuinely skewed/heavy-tailed (e.g. fourth-ventricle volume,
crowding ratio near its ceiling).

The negative log-likelihood (Jones & Pewsey 2009) is minimised with L-BFGS over the
spline coefficients plus ``epsilon`` and ``log delta``, with a ridge penalty for
smoothness. The fitted model is materialised on a dense age grid (mu, sigma) plus
the two scalar shape parameters, so it serialises to plain JSON like the other arms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SHASHModel:
    measure: str
    sex: str
    n: int
    epsilon: float
    delta: float
    age_grid: np.ndarray
    mu_grid: np.ndarray
    sigma_grid: np.ndarray
    age_lo: float
    age_hi: float
    loglik: float = float("nan")

    # -- mu / sigma at any age ------------------------------------------- #
    def _ms(self, age):
        age = np.atleast_1d(np.asarray(age, float))
        mu = np.interp(age, self.age_grid, self.mu_grid)
        sigma = np.interp(age, self.age_grid, self.sigma_grid)
        return mu, sigma

    def zscore(self, age, y):
        mu, sigma = self._ms(age)
        y = np.atleast_1d(np.asarray(y, float))
        S = (y - mu) / np.maximum(sigma, 1e-12)
        T = self.delta * np.arcsinh(S) - self.epsilon
        return np.sinh(T)

    def percentile(self, age, y):
        from scipy.stats import norm
        return 100.0 * norm.cdf(self.zscore(age, y))

    def value_at_centile(self, age, centile):
        from scipy.stats import norm
        zc = float(norm.ppf(np.clip(centile / 100.0, 1e-6, 1 - 1e-6)))
        mu, sigma = self._ms(age)
        S = np.sinh((np.arcsinh(zc) + self.epsilon) / self.delta)
        return mu + sigma * S

    def in_support(self, age, margin=1.0) -> bool:
        return self.age_lo - margin <= float(age) <= self.age_hi + margin

    def mean_loglik(self, age, y) -> float:
        mu, sigma = self._ms(age)
        y = np.atleast_1d(np.asarray(y, float))
        return float(np.mean(_shash_logpdf(y, mu, sigma, self.epsilon, self.delta)))

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "n": self.n,
            "epsilon": self.epsilon, "delta": self.delta, "loglik": self.loglik,
            "age_lo": self.age_lo, "age_hi": self.age_hi,
            "age_grid": [round(float(x), 3) for x in self.age_grid],
            "mu_grid": [round(float(x), 6) for x in self.mu_grid],
            "sigma_grid": [round(float(x), 6) for x in self.sigma_grid],
        }

    @classmethod
    def from_json(cls, d: dict) -> SHASHModel:
        return cls(
            measure=d["measure"], sex=d["sex"], n=int(d["n"]),
            epsilon=float(d["epsilon"]), delta=float(d["delta"]),
            age_grid=np.asarray(d["age_grid"], float), mu_grid=np.asarray(d["mu_grid"], float),
            sigma_grid=np.asarray(d["sigma_grid"], float),
            age_lo=float(d["age_lo"]), age_hi=float(d["age_hi"]),
            loglik=float(d.get("loglik", float("nan"))),
        )


def _shash_logpdf(y, mu, sigma, epsilon, delta):
    sigma = np.maximum(sigma, 1e-12)
    S = (y - mu) / sigma
    asinhS = np.arcsinh(S)
    T = delta * asinhS - epsilon
    z = np.sinh(T)
    # log f = -0.5 log(2pi) + log(delta) - log(sigma) + log cosh(T)
    #         - 0.5 log(1 + S^2) - 0.5 z^2
    return (-0.5 * np.log(2 * np.pi) + np.log(delta) - np.log(sigma)
            + np.log(np.cosh(T)) - 0.5 * np.log1p(S**2) - 0.5 * z**2)


def fit_shash(measure: str, sex: str, age, y, curve=None) -> SHASHModel | None:
    """Two-stage maximum-likelihood SHASH fit. None if < 30 finite points.

    Stage 1 takes the robust GPR mean ``mu0(age)`` and heteroscedastic SD
    ``sigma0(age)`` from ``fit_normative_curve`` (already fast and regularised).
    Stage 2 then maximises the SHASH likelihood over just **four scalars** - a
    location shift ``c`` and log-scale ``ls`` (a global correction to mu0/sigma0) plus
    the skew ``epsilon`` and log-kurtosis ``log delta``. Because

        mu  = mu0 + sigma0 * c,   sigma = sigma0 * exp(ls)

    this is an exact SHASH fit *conditional on the GPR-estimated mean/variance shape*,
    and reduces a ~14-parameter spline optimisation to a trivial 4-scalar one - so it
    is fast enough to fit for every measure and sex band, while remaining a genuine
    maximum-likelihood skew+kurtosis model that reduces to the Gaussian at
    ``epsilon = 0, delta = 1``.
    """
    from scipy.optimize import minimize

    from .curves import fit_normative_curve

    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 30:
        return None

    if curve is None:
        curve = fit_normative_curve(measure, sex, age, y)
    if curve is None:
        return None
    mu0 = np.interp(age, curve.age_grid, curve.mu_grid)
    sig0 = np.maximum(np.interp(age, curve.age_grid, curve.sigma_grid), 1e-12)

    def nll(p):
        c, ls, eps, ld = p
        sc = np.exp(np.clip(ls, -3, 3))
        delta = np.exp(np.clip(ld, -2.5, 2.5))
        mu = mu0 + sig0 * c
        sigma = sig0 * sc
        return -np.sum(_shash_logpdf(y, mu, sigma, eps, delta))

    try:
        res = minimize(nll, np.array([0.0, 0.0, 0.0, 0.0]), method="L-BFGS-B",
                       bounds=[(-3, 3), (-2, 2), (-3, 3), (-2.5, 2.5)],
                       options={"maxiter": 200, "ftol": 1e-8})
        if not np.all(np.isfinite(res.x)):
            raise ValueError
    except Exception:
        try:
            res = minimize(nll, np.array([0.0, 0.0, 0.0, 0.0]), method="Nelder-Mead",
                           options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-4})
        except Exception:
            return None
    c, ls, eps, ld = res.x
    sc = float(np.exp(np.clip(ls, -3, 3)))
    epsilon = float(eps)
    delta = float(np.exp(np.clip(ld, -2.5, 2.5)))

    mu_grid = curve.mu_grid + curve.sigma_grid * c
    sigma_grid = np.maximum(curve.sigma_grid * sc, 1e-9)
    ll = float(np.mean(_shash_logpdf(y, mu0 + sig0 * c, sig0 * sc, epsilon, delta)))
    return SHASHModel(measure=measure, sex=sex, n=int(len(age)),
                      epsilon=epsilon, delta=delta, age_grid=curve.age_grid,
                      mu_grid=mu_grid, sigma_grid=sigma_grid,
                      age_lo=float(age.min()), age_hi=float(age.max()), loglik=ll)
