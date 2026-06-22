"""Cross-site harmonisation (ComBat-style location/scale adjustment).

Multi-site MRI carries scanner effects (the MixedLM arm shows ICCs of ~0.06-0.23
across the PF measures - non-trivial, especially for brain-stem). ComBat (Johnson
2007; Fortin 2017 for neuroimaging) removes the additive and multiplicative site
effects **while preserving the biological covariates** (age, sex) so that pooling
sites does not erase real development:

1. regress out the biological design (age spline + sex) and pool the residual SD,
2. estimate each site's location ``gamma`` and scale ``delta`` on the standardised
   residuals (with light empirical-Bayes shrinkage toward the across-site mean,
   which stabilises small sites), and
3. subtract ``gamma`` and divide by ``delta``, then map back.

Harmonisation is **optional** and off by default in the trained model: a normative
reference is most honest when the user can choose raw vs harmonised. When on, the
learned site parameters are stored so a *new* subject from a known site can be
projected onto the harmonised reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class HarmonizationModel:
    measure: str
    grand_mean: float
    pooled_sd: float
    site_gamma: dict = field(default_factory=dict)    # site -> additive shift (std units)
    site_delta: dict = field(default_factory=dict)    # site -> scale (std units)

    def apply(self, value: float, site: str, bio_pred: float) -> float:
        g = self.site_gamma.get(site, 0.0)
        d = self.site_delta.get(site, 1.0) or 1.0
        z = (value - bio_pred) / (self.pooled_sd or 1.0)
        z_adj = (z - g) / d
        return float(z_adj * self.pooled_sd + bio_pred)

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "grand_mean": self.grand_mean,
            "pooled_sd": self.pooled_sd, "site_gamma": self.site_gamma,
            "site_delta": self.site_delta,
        }


def _bio_design(age, sex):
    age = np.asarray(age, float)
    f = (np.asarray(sex, object) == "F").astype(float)
    # cubic in age + sex, with an intercept
    return np.column_stack([np.ones_like(age), age, age**2, age**3, f])


def fit_combat(measure: str, age, y, site, sex, eb: bool = True):
    """Fit a ComBat-style harmonisation model and return (model, harmonised_y)."""
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    site = np.asarray(site, object)
    X = _bio_design(age, sex)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    bio = X @ beta
    resid = y - bio
    pooled_sd = float(np.std(resid, ddof=1)) or 1.0
    z = resid / pooled_sd

    sites = np.unique(site)
    gamma = {s: float(z[site == s].mean()) for s in sites}
    delta = {s: float(np.std(z[site == s], ddof=1)) if np.sum(site == s) > 1 else 1.0
             for s in sites}

    if eb and len(sites) >= 3:
        # light empirical-Bayes shrinkage of gamma/delta toward the across-site mean
        gbar = float(np.mean(list(gamma.values())))
        gvar = float(np.var(list(gamma.values())) or 1e-6)
        dbar = float(np.mean(list(delta.values())))
        for s in sites:
            n = int(np.sum(site == s))
            w = n / (n + 1.0)           # shrink small sites more
            gamma[s] = w * gamma[s] + (1 - w) * gbar
            delta[s] = w * delta[s] + (1 - w) * dbar
            # keep delta positive / not collapsing
            delta[s] = max(delta[s], 0.25)
        _ = gvar

    model = HarmonizationModel(measure=measure, grand_mean=float(np.mean(y)),
                               pooled_sd=pooled_sd, site_gamma=gamma, site_delta=delta)
    harmonised = np.array([model.apply(y[i], str(site[i]), bio[i]) for i in range(len(y))])
    return model, harmonised
