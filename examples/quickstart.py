"""Minimal quickstart: build a reference, score a value, forecast.

Run after fetching data (chi-morph-growth fetch). RESEARCH USE ONLY.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from chimorph_growth.data import build_cohort
from chimorph_growth.model import fit_normative_model

# 1. real reference cohort (ABIDE-I typically-developing controls, <= 22 y)
cohort = build_cohort("abide_i", controls_only=True).filter(age_max=22)
print("reference:", cohort.summary()["n"], "subjects,", cohort.summary()["n_sites"], "sites")

# 2. fit the normative model
model = fit_normative_model(cohort, harmonize=True)
model.meta["n_subjects"] = len(cohort)

# 3. turn a raw measurement into an age/sex percentile
score = model.score("cerebellum_vol", age=9.0, sex="M", value=105000.0)
print(score.statement())

# 4. full per-subject deviation vector ("pediatric CMSS components")
cmss = model.cmss("demo", 9.0, "M",
                  {"cerebellum_vol": 105000, "brainstem_vol": 18000, "crowding_ratio": 0.99})
print("mean|z| =", round(cmss.mean_abs_z, 2))

# 5. forecast future crowding
fc = model.forecast("crowding_ratio", 9.0, "M", 0.99, horizons=(1, 3, 5))
for p in fc.points:
    print(f"  age {p.age_years:.0f} -> {p.expected:.4f} [{p.lo:.4f}, {p.hi:.4f}]")
