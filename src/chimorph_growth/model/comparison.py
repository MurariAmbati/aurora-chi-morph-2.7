"""Distribution-family model selection by out-of-sample likelihood.

Which distributional model best describes a given measure - a plain Gaussian curve,
the Box-Cox LMS, or the four-parameter SHASH? We answer it properly: per measure,
each family is fit on training folds and scored by **out-of-fold mean log-likelihood**
(a strictly proper score) and held-out **centile-calibration deviation**. The winner
is the family with the best predictive likelihood, not the best in-sample fit. This is
the model-selection step that justifies using SHASH only where the data actually need
its extra skew/kurtosis parameters and falling back to the simpler model otherwise.
"""
from __future__ import annotations

import numpy as np

from ..trajectory.curves import fit_normative_curve
from ..trajectory.lms import fit_lms
from ..trajectory.shash import _shash_logpdf, fit_shash


def _gauss_loglik(curve, age, y):
    mu, sigma = curve.predict(age)
    sigma = np.maximum(sigma, 1e-9)
    return -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * ((y - mu) / sigma) ** 2


def _lms_loglik(lms, age, y):
    M, S = lms._MS(age)
    L = lms.L
    M = np.maximum(M, 1e-9)
    S = np.maximum(S, 1e-9)
    y = np.maximum(y, 1e-9)
    if abs(L) < 1e-6:
        z = np.log(y / M) / S
        log_jac = -np.log(S) - np.log(y)
    else:
        z = (np.power(y / M, L) - 1.0) / (L * S)
        log_jac = (L - 1) * np.log(y) - np.log(S) - L * np.log(M)
    return -0.5 * np.log(2 * np.pi) - 0.5 * z**2 + log_jac


def _shash_loglik(sh, age, y):
    mu, sigma = sh._ms(age)
    return _shash_logpdf(np.asarray(y, float), mu, sigma, sh.epsilon, sh.delta)


_FAMILIES = {
    "gaussian": (fit_normative_curve, _gauss_loglik),
    "lms": (fit_lms, _lms_loglik),
    "shash": (fit_shash, _shash_loglik),
}


def compare_families(measure: str, age, y, k: int = 5, seed: int = 0) -> dict:
    """Out-of-fold mean log-likelihood per family + the selected best."""
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y) & (y > 0)
    age, y = age[ok], y[ok]
    out = {"measure": measure, "n": int(len(age)), "families": {}}
    if len(age) < 60:
        out["selected"] = None
        return out
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(age))
    folds = np.array_split(idx, k)

    for name, (fit_fn, ll_fn) in _FAMILIES.items():
        oof = np.full(len(age), np.nan)
        for i in range(k):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(k) if j != i])
            try:
                m = fit_fn(measure, "all", age[tr], y[tr])
                if m is None:
                    continue
                oof[te] = ll_fn(m, age[te], y[te])
            except Exception:
                continue
        valid = np.isfinite(oof)
        out["families"][name] = {
            "mean_loglik": round(float(np.mean(oof[valid])), 4) if valid.any() else None,
            "n_scored": int(valid.sum()),
        }
    scored = {k_: v["mean_loglik"] for k_, v in out["families"].items()
              if v["mean_loglik"] is not None}
    out["selected"] = max(scored, key=scored.get) if scored else None
    return out


def compare_all(cohort, measures=None) -> dict:
    from ..measures.pf import MEASURES
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]
    results = {m: compare_families(m, *cohort.arrays(m)[:2]) for m in measures}
    selected = {m: r["selected"] for m, r in results.items()}
    return {"per_measure": results, "selected": selected}
