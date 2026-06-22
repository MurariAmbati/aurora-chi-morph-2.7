"""Cross-validation of the trajectory: predictive R^2 and cross-scanner transfer.

Two complementary splits:

* **k-fold** - random folds; the mean curve's out-of-fold predictive R^2 says how
  much of the age-related variance the trajectory actually captures (a sanity bound,
  not a claim that the residual is noise: much of it is real biological spread).
* **leave-site-out** - train on all-but-one acquisition site, test on the held-out
  site. This is the honest generalisation test for a *new scanner*: it reports both
  the predictive R^2 and whether the held-out site's z-scores stay ~N(0,1). A large
  drop, or z-scores with the wrong mean/SD on a new site, is the signature of
  uncorrected scanner effects (and the argument for harmonisation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trajectory.curves import fit_normative_curve


@dataclass
class CVResult:
    measure: str
    kind: str
    r2: float
    folds: list
    z_mean: float | None = None
    z_sd: float | None = None

    def to_json(self) -> dict:
        return {"measure": self.measure, "kind": self.kind, "r2": self.r2,
                "folds": self.folds, "z_mean": self.z_mean, "z_sd": self.z_sd}


def _r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) or 1.0
    return 1.0 - ss_res / ss_tot


def kfold_r2(measure: str, age, y, k: int = 5, seed: int = 0) -> CVResult | None:
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 40:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(age))
    folds = np.array_split(idx, k)
    preds = np.full(len(age), np.nan)
    fold_r2 = []
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        curve = fit_normative_curve(measure, "all", age[train], y[train])
        if curve is None:
            continue
        mu, _ = curve.predict(age[test])
        preds[test] = mu
        fold_r2.append(round(_r2(y[test], mu), 4))
    m = np.isfinite(preds)
    return CVResult(measure, "kfold", round(_r2(y[m], preds[m]), 4), fold_r2)


def leave_site_out(measure: str, age, y, site, min_test: int = 15) -> CVResult | None:
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    site = np.asarray(site, object)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y, site = age[ok], y[ok], site[ok]
    sites = [s for s in np.unique(site) if np.sum(site == s) >= min_test]
    if len(sites) < 2:
        return None
    preds = np.full(len(age), np.nan)
    zs = []
    per_site = []
    for s in sites:
        test = site == s
        train = ~test
        curve = fit_normative_curve(measure, "all", age[train], y[train])
        if curve is None:
            continue
        mu, sd = curve.predict(age[test])
        preds[test] = mu
        z = (y[test] - mu) / np.maximum(sd, 1e-9)
        zs.append(z)
        per_site.append({"site": str(s), "n": int(test.sum()),
                         "r2": round(_r2(y[test], mu), 4),
                         "z_mean": round(float(z.mean()), 3)})
    m = np.isfinite(preds)
    allz = np.concatenate(zs) if zs else np.array([0.0])
    return CVResult(measure, "leave_site_out", round(_r2(y[m], preds[m]), 4),
                    per_site, round(float(allz.mean()), 3), round(float(allz.std()), 3))
