"""Trajectory fitters: normative curve, LMS, quantile centiles, forecasting."""
from __future__ import annotations

import numpy as np
import pytest

from chimorph_growth.trajectory.curves import NormativeCurve, fit_normative_curve
from chimorph_growth.trajectory.forecast import forecast_trajectory
from chimorph_growth.trajectory.lms import LMSModel, fit_lms
from chimorph_growth.trajectory.quantile import fit_quantile_centiles


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.uniform(6, 20, n)
    mu = 100000 + 30000 / (1 + np.exp(-0.4 * (age - 11)))
    y = mu + rng.normal(0, 5000, n)
    return age, y


def test_curve_fit_and_zscore():
    age, y = _data()
    c = fit_normative_curve("cerebellum_vol", "all", age, y)
    assert c is not None
    # median value scores near z=0 / 50th percentile
    mid = c.value_at_centile(12.0, 50)
    z = float(np.ravel(c.zscore(12.0, mid))[0])
    assert abs(z) < 0.2
    pct = float(np.ravel(c.percentile(12.0, mid))[0])
    assert 40 < pct < 60


def test_curve_centiles_ordered():
    age, y = _data()
    c = fit_normative_curve("m", "all", age, y)
    p3 = float(np.ravel(c.value_at_centile(12, 3))[0])
    p50 = float(np.ravel(c.value_at_centile(12, 50))[0])
    p97 = float(np.ravel(c.value_at_centile(12, 97))[0])
    assert p3 < p50 < p97


def test_curve_serialization_roundtrip():
    age, y = _data()
    c = fit_normative_curve("m", "all", age, y)
    c2 = NormativeCurve.from_json(c.to_json())
    z1 = float(np.ravel(c.zscore(13, 120000))[0])
    z2 = float(np.ravel(c2.zscore(13, 120000))[0])
    assert abs(z1 - z2) < 1e-3


def test_curve_min_points():
    assert fit_normative_curve("m", "all", [1, 2, 3], [1, 2, 3]) is None


def test_lms_fit_and_percentile():
    age, y = _data()
    lms = fit_lms("m", "all", age, y)
    assert isinstance(lms, LMSModel)
    # z of the median curve ~ 0
    grid = lms.age_grid
    med = lms.value_at_centile(grid, 50)
    z = lms.zscore(grid, med)
    assert np.nanmax(np.abs(z)) < 0.05


def test_lms_centiles_monotone():
    age, y = _data()
    lms = fit_lms("m", "all", age, y)
    p10 = np.ravel(lms.value_at_centile(lms.age_grid, 10))
    p50 = np.ravel(lms.value_at_centile(lms.age_grid, 50))
    p90 = np.ravel(lms.value_at_centile(lms.age_grid, 90))
    assert np.all(p10 <= p50 + 1e-6) and np.all(p50 <= p90 + 1e-6)


def test_quantile_centiles_noncrossing():
    age, y = _data()
    qc = fit_quantile_centiles("m", "all", age, y)
    assert qc is not None
    cs = sorted(qc.curves)
    stack = np.vstack([qc.curves[c] for c in cs])
    assert np.all(np.diff(stack, axis=0) >= -1e-6)   # sorted -> non-crossing


def test_forecast_widens_and_flags_extrapolation():
    age, y = _data()
    lms = fit_lms("crowding_ratio", "all", age, y)
    fc = forecast_trajectory(lms, "crowding_ratio", "all", 12.0,
                             float(np.ravel(lms.value_at_centile(12, 50))[0]),
                             horizons=(1, 3, 30))
    assert fc is not None
    widths = [p.hi - p.lo for p in fc.points]
    assert widths[1] >= widths[0]            # interval grows with horizon
    assert fc.points[-1].extrapolated         # +30y is well beyond support
