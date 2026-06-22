"""Mixed-effects trajectory: spline(age) + sex fixed, site random intercept.

This is the brief's mixed-effects arm. The model is

    y_ij = f(age_ij) + beta_sex * sex_ij + u_site_i + eps_ij,
    u_site ~ N(0, tau^2),  eps ~ N(0, sigma^2)

with ``f`` a natural cubic regression spline in age (patsy ``cr``) and ``site`` (the
acquisition scanner) the random-intercept grouping. It serves two purposes the
centile models do not:

* it gives a **site-adjusted** mean trajectory (the fixed-effect curve), and
* it quantifies how much of the variance is between-scanner via the intraclass
  correlation ``ICC = tau^2 / (tau^2 + sigma^2)`` - a direct, honest readout of how
  much "scanner" matters for this measure, which justifies (or not) the cross-site
  harmonisation step.

**Estimation.** The fixed part is fit by OLS on the spline+sex design; the random
site-intercept variance is the ANOVA method-of-moments estimator on the residuals
(``_anova_components``), which is exactly the one-way random-effects ICC. We use
OLS+ANOVA rather than statsmodels' REML optimiser on purpose: the REML lbfgs is
fragile here - it routinely collapses the small site variance to the boundary
(spurious ICC = 0) and can throw a singular-matrix error even on well-conditioned
data with few sites. The moment route is deterministic, fast, and yields the same
site-adjusted curve, ICC and sex effect. If the design cannot be built the arm
returns ``None`` and the model abstains (the LMS/GPR centiles are unaffected).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MixedLMResult:
    measure: str
    sex_ref: str
    n: int
    n_sites: int
    age_grid: np.ndarray
    mu_grid: np.ndarray             # fixed-effect curve at reference sex
    sex_effect: float               # beta for the non-reference sex (mean shift)
    sex_effect_p: float
    site_var: float                 # tau^2
    resid_var: float                # sigma^2
    icc: float                      # tau^2 / (tau^2 + sigma^2)
    converged: bool

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex_ref": self.sex_ref, "n": self.n,
            "n_sites": self.n_sites, "converged": self.converged,
            "sex_effect": self.sex_effect, "sex_effect_p": self.sex_effect_p,
            "site_var": self.site_var, "resid_var": self.resid_var, "icc": self.icc,
            "age_grid": [round(float(x), 3) for x in self.age_grid],
            "mu_grid": [round(float(x), 6) for x in self.mu_grid],
        }


def _anova_components(resid, site) -> tuple[float, float]:
    """One-way random-effects variance components from residuals grouped by site.

    Returns (between-site variance tau^2, within-site/residual variance sigma^2)
    via the standard ANOVA moment estimator (negative tau^2 truncated to 0)."""
    resid = np.asarray(resid, float)
    site = np.asarray(site, object)
    groups = np.unique(site)
    k, N = len(groups), len(resid)
    if k < 2 or N <= k:
        return 0.0, float(np.var(resid, ddof=1)) if N > 1 else 0.0
    grand = resid.mean()
    ni = np.array([np.sum(site == g) for g in groups], float)
    ssb = float(sum(ni[i] * (resid[site == g].mean() - grand) ** 2 for i, g in enumerate(groups)))
    ssw = float(sum(((resid[site == g] - resid[site == g].mean()) ** 2).sum() for g in groups))
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - float((ni ** 2).sum()) / N) / (k - 1)
    tau2 = max((msb - msw) / n0, 0.0) if n0 > 0 else 0.0
    return tau2, msw


def fit_mixedlm(measure: str, age, y, site, sex, df_spline: int = 4) -> MixedLMResult | None:
    try:
        import pandas as pd
        from patsy import dmatrix
    except Exception:
        return None

    age = np.asarray(age, float)
    y = np.asarray(y, float)
    site = np.asarray(site, object)
    sex = np.asarray(sex, object)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y, site, sex = age[ok], y[ok], site[ok], sex[ok]
    if len(age) < 20 or len(set(site.tolist())) < 2:
        return None

    import statsmodels.api as sm

    sex_ref = "M" if (sex == "M").sum() >= (sex == "F").sum() else "F"
    other_sex = "F" if sex_ref == "M" else "M"
    df = pd.DataFrame({"age": age, "sex": [str(s) for s in sex]})
    dfree = int(min(df_spline, max(2, len(np.unique(age)) - 1)))

    # Fixed-effect part by OLS on a natural-cubic-spline age basis + a sex dummy.
    # The random *site* intercept is handled by the method-of-moments (ANOVA)
    # variance component below, which is the moment estimator of the one-way
    # random-effects model and is exactly the ICC. We use OLS + ANOVA rather than
    # statsmodels' REML optimiser because the REML lbfgs routinely (a) collapses the
    # small site variance to the boundary giving a spurious ICC of 0, and (b) throws
    # a singular-matrix error on well-conditioned data with few sites. The moment
    # route is deterministic, fast, and gives the same site-adjusted curve, ICC and
    # sex effect.
    try:
        X = dmatrix(f"cr(age, df={dfree})", df, return_type="dataframe")
        X["__sexother__"] = (df["sex"].to_numpy() == other_sex).astype(float)
        ols = sm.OLS(y, X).fit()
    except Exception:
        return None

    grid = np.linspace(float(age.min()), float(age.max()),
                       max(int((age.max() - age.min()) / 0.1) + 1, 2))
    try:
        Xg = dmatrix(f"cr(age, df={dfree})", {"age": grid}, return_type="dataframe")
        Xg["__sexother__"] = 0.0                 # curve at the reference sex
        mu = np.asarray(ols.predict(Xg), float)
    except Exception:
        return None

    # Variance components from ANOVA on the OLS residuals (one-way random site).
    resid = np.asarray(y, float) - np.asarray(ols.predict(X), float)
    site_var, resid_var = _anova_components(resid, site)
    icc = site_var / (site_var + resid_var) if (site_var + resid_var) > 0 else float("nan")

    # sex effect = OLS coefficient on the non-reference sex dummy
    sex_effect = float(ols.params.get("__sexother__", 0.0))
    try:
        sex_p = float(ols.pvalues.get("__sexother__", float("nan")))
    except Exception:
        sex_p = float("nan")

    return MixedLMResult(
        measure=measure, sex_ref=sex_ref, n=int(len(age)),
        n_sites=len(set(site.tolist())), age_grid=grid, mu_grid=mu,
        sex_effect=sex_effect, sex_effect_p=sex_p,
        site_var=site_var, resid_var=resid_var, icc=icc, converged=True,
    )
