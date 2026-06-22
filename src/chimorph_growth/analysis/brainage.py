"""Morphometric "posterior-fossa age" and the PF-age gap.

Instead of asking where one measure sits, we ask: **how old does this posterior
fossa look** from all its measures together? A ridge regression predicts
chronological age from the PF feature vector; the **PF-age gap** (predicted minus
chronological age) is a compact maturation index - positive = the fossa looks older
(more mature) than the child's age, negative = younger.

Two methodological points are handled explicitly:

* **Bias correction.** Age-prediction from a noisy signal regresses toward the mean
  (old subjects under-predicted, young over-predicted). We fit the standard linear
  correction (de Lange & Cole) on the training set and apply it, so the gap is not an
  artefact of that bias.
* **Honest accuracy.** Reported MAE / R^2 are **cross-validated** (out-of-fold), and
  the feature standardisation is fit on the training folds only.

This is a descriptive maturation summary, not a clinical age or a diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_FEATURES = ("cerebellum_vol", "brainstem_vol", "fourth_ventricle_vol",
                    "crowding_ratio", "cerebellum_frac", "pf_contents_frac")


@dataclass
class BrainAgeModel:
    features: list[str]
    coef: np.ndarray
    intercept: float
    feat_mean: np.ndarray
    feat_sd: np.ndarray
    bias_slope: float
    bias_intercept: float
    cv_mae: float
    cv_r2: float
    age_lo: float
    age_hi: float
    notes: list[str] = field(default_factory=list)

    def predict(self, measures: dict[str, float]) -> dict | None:
        x = []
        for f in self.features:
            v = measures.get(f)
            if v is None or not np.isfinite(v):
                return None
            x.append(v)
        xs = (np.asarray(x, float) - self.feat_mean) / self.feat_sd
        raw = float(xs @ self.coef + self.intercept)
        # de Lange bias correction, but with the slope floored so a weak predictor
        # (small slope) cannot explode the correction; the corrected age is then
        # clamped to a sensible extrapolation window.
        slope = max(self.bias_slope, 0.5)
        corrected = (raw - self.bias_intercept) / slope
        corrected = float(np.clip(corrected, self.age_lo - 3, self.age_hi + 5))
        return {"pf_age_raw": round(raw, 2), "pf_age": corrected}

    def reliability(self) -> str:
        return "good" if self.cv_r2 >= 0.4 else ("moderate" if self.cv_r2 >= 0.2 else "low")

    def gap(self, measures: dict[str, float], chronological_age: float) -> dict | None:
        pred = self.predict(measures)
        if pred is None:
            return None
        return {"pf_age": round(pred["pf_age"], 2),
                "chronological_age": chronological_age,
                "pf_age_gap": round(pred["pf_age"] - chronological_age, 2),
                "cv_r2": self.cv_r2, "cv_mae": self.cv_mae,
                "reliability": self.reliability(),
                "in_support": self.age_lo - 1 <= chronological_age <= self.age_hi + 1}

    def to_json(self) -> dict:
        return {
            "features": self.features, "coef": [float(c) for c in self.coef],
            "intercept": self.intercept,
            "feat_mean": [float(m) for m in self.feat_mean],
            "feat_sd": [float(s) for s in self.feat_sd],
            "bias_slope": self.bias_slope, "bias_intercept": self.bias_intercept,
            "cv_mae": self.cv_mae, "cv_r2": self.cv_r2,
            "age_lo": self.age_lo, "age_hi": self.age_hi, "notes": self.notes,
        }

    @classmethod
    def from_json(cls, d: dict) -> BrainAgeModel:
        return cls(features=d["features"], coef=np.asarray(d["coef"], float),
                   intercept=float(d["intercept"]), feat_mean=np.asarray(d["feat_mean"], float),
                   feat_sd=np.asarray(d["feat_sd"], float), bias_slope=float(d["bias_slope"]),
                   bias_intercept=float(d["bias_intercept"]), cv_mae=float(d["cv_mae"]),
                   cv_r2=float(d["cv_r2"]), age_lo=float(d["age_lo"]), age_hi=float(d["age_hi"]),
                   notes=d.get("notes", []))


def _design(cohort, features):
    X, ages = [], []
    for s in cohort.subjects:
        if not np.isfinite(s.age_years):
            continue
        row = [s.measures.get(f) for f in features]
        if any(v is None or not np.isfinite(v) for v in row):
            continue
        X.append(row)
        ages.append(s.age_years)
    return np.asarray(X, float), np.asarray(ages, float)


def fit_pf_age(cohort, features=DEFAULT_FEATURES, alpha: float = 10.0,
               k: int = 5, seed: int = 0) -> BrainAgeModel | None:
    features = [f for f in features if all(
        f in s.measures for s in cohort.subjects[:1])] or list(features)
    X, age = _design(cohort, features)
    if len(age) < 40:
        return None
    from sklearn.linear_model import Ridge

    # cross-validated out-of-fold predictions
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(age))
    folds = np.array_split(idx, k)
    oof = np.full(len(age), np.nan)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        m = Ridge(alpha=alpha).fit((X[tr] - mu) / sd, age[tr])
        oof[te] = m.predict((X[te] - mu) / sd)
    cv_mae = float(np.mean(np.abs(oof - age)))
    ss_res = float(np.sum((age - oof) ** 2))
    ss_tot = float(np.sum((age - age.mean()) ** 2)) or 1.0
    cv_r2 = 1.0 - ss_res / ss_tot

    # final model on all data + bias-correction line (predicted ~ slope*age + intercept)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    final = Ridge(alpha=alpha).fit((X - mu) / sd, age)
    pred = final.predict((X - mu) / sd)
    bslope, bint = np.polyfit(age, pred, 1)
    return BrainAgeModel(
        features=list(features), coef=final.coef_, intercept=float(final.intercept_),
        feat_mean=mu, feat_sd=sd, bias_slope=float(bslope), bias_intercept=float(bint),
        cv_mae=round(cv_mae, 3), cv_r2=round(cv_r2, 4),
        age_lo=float(age.min()), age_hi=float(age.max()),
        notes=[f"ridge alpha={alpha}, {k}-fold CV, de Lange bias-corrected"],
    )
