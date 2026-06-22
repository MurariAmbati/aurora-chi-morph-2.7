"""Multivariate normative model - the proper integrated deviation.

The per-measure z-scores are not independent: a child with a small cerebellum
tends to have a small brain-stem. Summing or averaging |z| (as the basic CMSS
vector does) ignores that correlation and double-counts redundant measures. The
correct multivariate statistic is the **Mahalanobis distance**

    D^2 = z^T R^-1 z

where ``z`` is the vector of marginal normative deviations and ``R`` is their
correlation in the reference population. Under the typical-development null,
``D^2 ~ chi^2_k`` (k = number of measures), which gives a single calibrated
**multivariate percentile / p-value** for "how unusual is this whole posterior-fossa
configuration", correctly weighting correlated measures.

Two robustness choices matter:

* ``R`` is estimated with **Ledoit-Wolf shrinkage** so it stays invertible even when
  measures are near-collinear (cerebellum vs PF-contents are almost redundant);
* scoring uses the **sub-correlation** for whatever measures a subject actually has,
  so a partial measurement still yields a valid (lower-dimensional) Mahalanobis p.

``deviation_modes`` adds a PCA of the reference z-vectors: the eigenvectors are the
dominant **co-deviation patterns** (e.g. "global PF size" vs "crowding-specific"),
and a subject can be projected onto them to describe *how* they deviate, not just
how much.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# A weakly-redundant core set (avoids the near-perfect collinearity of the raw
# volume stack). Callers can override.
DEFAULT_CORE = ("cerebellum_frac", "brainstem_vol", "fourth_ventricle_vol", "crowding_ratio")


@dataclass
class MultivariateNormative:
    measures: list[str]
    R: np.ndarray                       # reference correlation (shrunk)
    R_inv: np.ndarray
    sex: str
    n: int
    eig_values: np.ndarray = field(default_factory=lambda: np.array([]))
    eig_vectors: np.ndarray = field(default_factory=lambda: np.array([]))

    def _sub(self, present: list[str]):
        idx = [self.measures.index(m) for m in present]
        R = self.R[np.ix_(idx, idx)]
        return np.linalg.pinv(R), idx

    def mahalanobis(self, z_by_measure: dict[str, float]) -> dict:
        present = [m for m in self.measures
                   if m in z_by_measure and np.isfinite(z_by_measure[m])]
        if not present:
            return {"available": False}
        z = np.array([z_by_measure[m] for m in present], float)
        Rinv, _ = self._sub(present)
        d2 = float(z @ Rinv @ z)
        k = len(present)
        from scipy.stats import chi2
        p_typical = float(chi2.cdf(d2, df=k))      # percentile within the null
        return {
            "available": True, "measures": present, "k": k,
            "mahalanobis_d2": d2, "mahalanobis_d": float(np.sqrt(d2)),
            "chi2_percentile": 100.0 * p_typical,
            "p_more_extreme": float(1.0 - p_typical),
        }

    def project_modes(self, z_by_measure: dict[str, float], n_modes: int = 3) -> list[dict]:
        if self.eig_vectors.size == 0:
            return []
        z = np.array([z_by_measure.get(m, 0.0) for m in self.measures], float)
        out = []
        for i in range(min(n_modes, self.eig_vectors.shape[1])):
            v = self.eig_vectors[:, i]
            out.append({
                "mode": i, "variance_explained": float(self.eig_values[i] / self.eig_values.sum()),
                "loading": {m: round(float(v[j]), 3) for j, m in enumerate(self.measures)},
                "subject_score": round(float(z @ v), 3),
            })
        return out

    def to_json(self) -> dict:
        return {
            "measures": self.measures, "sex": self.sex, "n": self.n,
            "R": [[round(float(x), 4) for x in row] for row in self.R],
            "eig_values": [round(float(x), 4) for x in self.eig_values],
            "eig_vectors": [[round(float(x), 4) for x in row] for row in self.eig_vectors],
        }

    @classmethod
    def from_json(cls, d: dict) -> MultivariateNormative:
        R = np.asarray(d["R"], float)
        return cls(measures=d["measures"], R=R, R_inv=np.linalg.pinv(R),
                   sex=d["sex"], n=int(d["n"]),
                   eig_values=np.asarray(d.get("eig_values", []), float),
                   eig_vectors=np.asarray(d.get("eig_vectors", []), float))


def _zmatrix(cohort, model, measures, sex_filter=None):
    rows = []
    for s in cohort.subjects:
        if sex_filter and s.sex != sex_filter:
            continue
        zr = []
        ok = True
        for m in measures:
            v = s.measures.get(m)
            if v is None or not np.isfinite(v):
                ok = False
                break
            sc = model.score(m, s.age_years, s.sex, v)
            if sc is None or not np.isfinite(sc.z):
                ok = False
                break
            zr.append(sc.z)
        if ok:
            rows.append(zr)
    return np.asarray(rows, float)


def fit_multivariate(cohort, model, measures=DEFAULT_CORE, sex: str = "all") -> MultivariateNormative | None:
    measures = [m for m in measures if model.has(m, "all")]
    if len(measures) < 2:
        return None
    Z = _zmatrix(cohort, model, measures, None if sex == "all" else sex)
    if Z.shape[0] < 20:
        return None
    try:
        from sklearn.covariance import LedoitWolf
        cov = LedoitWolf().fit(Z).covariance_
    except Exception:
        cov = np.cov(Z, rowvar=False)
    # convert covariance to correlation (z marginals are ~unit variance but not exactly)
    d = np.sqrt(np.clip(np.diag(cov), 1e-9, None))
    R = cov / np.outer(d, d)
    R = 0.5 * (R + R.T)
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    return MultivariateNormative(
        measures=list(measures), R=R, R_inv=np.linalg.pinv(R), sex=sex, n=int(Z.shape[0]),
        eig_values=vals[order], eig_vectors=vecs[:, order],
    )


def deviation_modes(mv: MultivariateNormative, n_modes: int = 3) -> list[dict]:
    """Describe the dominant co-deviation patterns in the reference correlation."""
    out = []
    if mv.eig_vectors.size == 0:
        return out
    for i in range(min(n_modes, mv.eig_vectors.shape[1])):
        v = mv.eig_vectors[:, i]
        out.append({
            "mode": i,
            "variance_explained": round(float(mv.eig_values[i] / mv.eig_values.sum()), 3),
            "loading": {m: round(float(v[j]), 3) for j, m in enumerate(mv.measures)},
        })
    return out
