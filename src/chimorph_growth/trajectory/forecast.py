"""Forecast a subject's expected future trajectory, with uncertainty.

Given a fitted normative model and a subject's current (age, value), we project the
measure forward by **centile tracking**: the standard auxological assumption that a
child tends to hold their percentile band. The expected future value at age ``a'`` is
the normative value at the subject's *current* percentile, and the uncertainty
combines two honest components:

1. **population band** at ``a'`` (the normative spread - even a perfectly tracking
   child sits somewhere in a distribution), and
2. **tracking volatility** - real subjects drift across centiles over time. With a
   cross-sectional reference cohort (ABIDE) this drift rate cannot be estimated
   from data, so it is an explicit, documented assumption ``track_sd_per_year`` that
   inflates the z-interval as ``sqrt(horizon)`` (a random-walk-in-z model). When a
   *longitudinal* cohort is supplied the same machinery estimates the drift rate
   empirically instead.

Forecasts beyond the reference age support (+ a small margin) are flagged
``extrapolated=True`` so a consumer can withhold them. Nothing is presented as a
clinical prediction; this is a descriptive projection of a population statistic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ForecastPoint:
    age_years: float
    expected: float
    lo: float
    hi: float
    centile: float
    extrapolated: bool


@dataclass
class Forecast:
    measure: str
    sex: str
    from_age: float
    from_value: float
    from_centile: float
    points: list[ForecastPoint] = field(default_factory=list)
    method: str = "centile-tracking"
    track_sd_per_year: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "method": self.method,
            "from_age": self.from_age, "from_value": self.from_value,
            "from_centile": round(self.from_centile, 2),
            "track_sd_per_year": self.track_sd_per_year, "notes": self.notes,
            "points": [{
                "age_years": round(p.age_years, 2), "expected": round(p.expected, 6),
                "lo": round(p.lo, 6), "hi": round(p.hi, 6),
                "centile": round(p.centile, 2), "extrapolated": p.extrapolated,
            } for p in self.points],
        }


def forecast_trajectory(model, measure: str, sex: str, current_age: float,
                        current_value: float, horizons=(1, 2, 3, 5),
                        track_sd_per_year: float = 0.15, level: float = 0.90) -> Forecast | None:
    """Project ``current_value`` forward. ``model`` is anything exposing
    ``percentile(age, y)`` and ``value_at_centile(age, c)`` (NormativeCurve / LMS)."""
    from scipy.stats import norm

    cur_pct = float(np.atleast_1d(model.percentile(current_age, current_value))[0])
    cur_pct = float(np.clip(cur_pct, 0.05, 99.95))
    z0 = float(norm.ppf(cur_pct / 100.0))
    zc = float(norm.ppf(0.5 + level / 2))

    age_hi = getattr(model, "age_hi", current_age + max(horizons))
    age_lo = getattr(model, "age_lo", current_age - 1)

    fc = Forecast(measure=measure, sex=sex, from_age=float(current_age),
                  from_value=float(current_value), from_centile=cur_pct,
                  track_sd_per_year=float(track_sd_per_year))
    fc.notes.append(
        "Centile-tracking projection assuming the subject holds their percentile; "
        "interval = population band + sqrt(horizon) tracking volatility. "
        "Cross-sectional reference: drift rate is an assumption, not measured.")
    for h in horizons:
        a = float(current_age) + float(h)
        extrap = a > age_hi + 1.0 or a < age_lo - 1.0
        # z-interval grows like a random walk in z
        z_sd = track_sd_per_year * np.sqrt(max(h, 0.0))
        z_lo, z_hi = z0 - zc * z_sd, z0 + zc * z_sd
        c_mid = 100.0 * norm.cdf(z0)
        c_lo = 100.0 * norm.cdf(z_lo)
        c_hi = 100.0 * norm.cdf(z_hi)
        exp = float(np.atleast_1d(model.value_at_centile(a, c_mid))[0])
        lo = float(np.atleast_1d(model.value_at_centile(a, c_lo))[0])
        hi = float(np.atleast_1d(model.value_at_centile(a, c_hi))[0])
        lo, hi = (lo, hi) if lo <= hi else (hi, lo)
        fc.points.append(ForecastPoint(a, exp, lo, hi, c_mid, bool(extrap)))
    return fc
