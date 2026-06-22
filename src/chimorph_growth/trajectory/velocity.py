"""Growth-velocity and -acceleration analysis (tempo, not just amplitude).

A normative *distance* curve answers "is this child's cerebellum the right size for
age". The *velocity* curve answers a different, complementary question central to
auxology: "is it growing at the right **rate**". We differentiate the fitted mean
trajectory to get

    velocity(age)      = d mu / d age            (mm^3 / year)
    acceleration(age)  = d^2 mu / d age^2

estimate a **bootstrap confidence band** on the velocity (resample subjects, refit,
recompute the derivative), and report the **peak growth velocity** and the **age at
peak velocity** - the standard descriptors of growth tempo. For an individual we add
a SITAR-style **maturational age**: the age at which the population median equals the
subject's value (invert the median curve), so a child can be described as
"developmentally ahead/behind" independently of absolute size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import fit_normative_curve


@dataclass
class VelocityResult:
    measure: str
    sex: str
    age_grid: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    velocity_lo: np.ndarray
    velocity_hi: np.ndarray
    peak_velocity: float
    age_at_peak: float
    n_boot: int

    def velocity_at(self, age) -> float:
        return float(np.interp(age, self.age_grid, self.velocity))

    def to_json(self) -> dict:
        return {
            "measure": self.measure, "sex": self.sex, "n_boot": self.n_boot,
            "peak_velocity": self.peak_velocity, "age_at_peak": self.age_at_peak,
            "age_grid": [round(float(a), 3) for a in self.age_grid],
            "velocity": [round(float(v), 4) for v in self.velocity],
            "acceleration": [round(float(v), 5) for v in self.acceleration],
            "velocity_lo": [round(float(v), 4) for v in self.velocity_lo],
            "velocity_hi": [round(float(v), 4) for v in self.velocity_hi],
        }


def growth_velocity(measure: str, sex, age, y, n_boot: int = 150, seed: int = 0,
                    level: float = 0.90) -> VelocityResult | None:
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(age) < 30:
        return None
    base = fit_normative_curve(measure, str(sex), age, y)
    if base is None:
        return None
    grid = base.age_grid
    vel = np.gradient(base.mu_grid, grid)
    acc = np.gradient(vel, grid)

    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(grid)))
    nb = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(age), len(age))
        c = fit_normative_curve(measure, str(sex), age[idx], y[idx])
        if c is None:
            continue
        boot[nb] = np.interp(grid, c.age_grid, np.gradient(c.mu_grid, c.age_grid))
        nb += 1
    if nb >= 10:
        lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
        lo = np.percentile(boot[:nb], lo_q, axis=0)
        hi = np.percentile(boot[:nb], hi_q, axis=0)
    else:
        lo = hi = vel
    ipk = int(np.argmax(vel))
    return VelocityResult(
        measure=measure, sex=str(sex), age_grid=grid, velocity=vel, acceleration=acc,
        velocity_lo=lo, velocity_hi=hi, peak_velocity=float(vel[ipk]),
        age_at_peak=float(grid[ipk]), n_boot=nb,
    )


def maturational_age(median_curve, value: float) -> float | None:
    """SITAR-style 'developmental age': the age whose population median equals
    ``value`` (monotone-segment inversion of the median curve). None if out of range."""
    grid = median_curve.age_grid
    med = np.ravel(median_curve.value_at_centile(grid, 50)) \
        if hasattr(median_curve, "value_at_centile") else median_curve.mu_grid
    med = np.asarray(med, float)
    if value <= med.min() or value >= med.max():
        return None
    # find a bracketing pair and linearly interpolate age
    for i in range(len(grid) - 1):
        a, b = med[i], med[i + 1]
        if (a - value) * (b - value) <= 0 and a != b:
            frac = (value - a) / (b - a)
            return float(grid[i] + frac * (grid[i + 1] - grid[i]))
    return None
