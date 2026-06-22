"""Distribution-free centile curves by quantile regression.

For each target centile ``q`` we fit a conditional-quantile spline curve
``Q_q(age)`` by linear quantile regression (Koenker) on a natural-cubic-spline
basis of age. Unlike LMS this assumes no parametric shape for the distribution, so
agreement between the LMS centiles and the quantile-regression centiles is a
genuine, independent check that the centiles are real and not an artefact of the
Box-Cox assumption (see ``validate/calibration.py``).

A practical wrinkle: separately-fit quantile curves can *cross* at the extremes in
sparse regions. We enforce non-crossing by sorting the per-age centile stack, which
is the standard cheap monotonic rearrangement (Chernozhukov et al.).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lms import STANDARD_CENTILES


@dataclass
class QuantileCentiles:
    measure: str
    sex: str
    n: int
    centiles: tuple
    age_grid: np.ndarray
    curves: dict           # centile(int) -> values on age_grid
    age_lo: float
    age_hi: float

    def value_at_centile(self, age, centile):
        c = int(centile)
        if c not in self.curves:
            # nearest available centile
            c = min(self.curves, key=lambda k: abs(k - centile))
        return np.interp(np.atleast_1d(np.asarray(age, float)), self.age_grid, self.curves[c])

    def percentile(self, age, y):
        """Interpolate a value's percentile from the centile stack at that age."""
        age = float(np.atleast_1d(age)[0])
        y = float(np.atleast_1d(y)[0])
        cs = sorted(self.curves)
        vals = [float(np.interp(age, self.age_grid, self.curves[c])) for c in cs]
        if y <= vals[0]:
            return float(cs[0])
        if y >= vals[-1]:
            return float(cs[-1])
        for i in range(len(cs) - 1):
            if vals[i] <= y <= vals[i + 1]:
                f = (y - vals[i]) / (vals[i + 1] - vals[i] + 1e-12)
                return float(cs[i] + f * (cs[i + 1] - cs[i]))
        return float(cs[-1])

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "n": self.n,
            "centiles": list(self.centiles), "age_lo": self.age_lo, "age_hi": self.age_hi,
            "age_grid": [round(float(x), 3) for x in self.age_grid],
            "curves": {str(k): [round(float(x), 6) for x in v] for k, v in self.curves.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> QuantileCentiles:
        return cls(
            measure=d["measure"], sex=d["sex"], n=int(d["n"]),
            centiles=tuple(d["centiles"]), age_grid=np.asarray(d["age_grid"], float),
            curves={int(k): np.asarray(v, float) for k, v in d["curves"].items()},
            age_lo=float(d["age_lo"]), age_hi=float(d["age_hi"]),
        )


def fit_quantile_centiles(measure: str, sex: str, age, y,
                          centiles=STANDARD_CENTILES, df_spline: int = 4) -> QuantileCentiles | None:
    try:
        from patsy import dmatrix
        from statsmodels.regression.quantile_regression import QuantReg
    except Exception:
        return None

    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 15:
        return None
    order = np.argsort(age)
    age, y = age[order], y[order]

    dfree = int(min(df_spline, max(2, len(np.unique(age)) - 1)))
    basis = f"cr(age, df={dfree})"
    X = dmatrix(basis, {"age": age}, return_type="dataframe")
    grid = np.linspace(float(age.min()), float(age.max()),
                       max(int((age.max() - age.min()) / 0.1) + 1, 2))
    Xg = dmatrix(basis, {"age": grid}, return_type="dataframe")

    import warnings
    curves: dict[int, np.ndarray] = {}
    with warnings.catch_warnings():
        # the IRLS quantile solver may hit its iteration cap on flat data; the
        # returned fit is still usable and we rearrange for monotonicity below.
        warnings.simplefilter("ignore")
        for c in centiles:
            q = c / 100.0
            try:
                res = QuantReg(y, X).fit(q=q, max_iter=2000)
                curves[int(c)] = np.asarray(Xg @ res.params, float)
            except Exception:
                continue
    if len(curves) < 2:
        return None

    # enforce non-crossing: sort the centile stack at every age
    cs = sorted(curves)
    stack = np.vstack([curves[c] for c in cs])
    stack = np.sort(stack, axis=0)
    curves = {c: stack[i] for i, c in enumerate(cs)}

    return QuantileCentiles(
        measure=measure, sex=sex, n=int(len(age)), centiles=tuple(cs),
        age_grid=grid, curves=curves, age_lo=float(age.min()), age_hi=float(age.max()),
    )
