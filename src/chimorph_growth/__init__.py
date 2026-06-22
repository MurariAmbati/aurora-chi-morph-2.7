"""chimorph_growth - CHI-MORPH module 2.7.

Normative pediatric posterior-fossa **growth-trajectory** models. Learns age/sex
reference curves and centiles for cerebellum volume, brain-stem volume, fourth-
ventricle volume, a PF-contents volume, and a PF crowding ratio - trained on real,
openly-shared FreeSurfer derivatives (ABIDE) - and turns a raw measurement into an
age/sex percentile and z-score ("this is the Nth percentile for a 9-year-old male"),
with crowding forecasting and a calibrated validation battery.

RESEARCH USE ONLY. Not a medical device. The percentiles are descriptive population
statistics, not clinical thresholds; no diagnosis, screening, triage, prognosis,
treatment selection, or autonomous action. No Chiari-detection or surgery-benefit
accuracy is claimed. No synthetic subjects contribute to any reported number.
"""
from __future__ import annotations

# Lightweight surface. Heavy submodules (statsmodels fits, api) import lazily.
from .data.cohort import Cohort, Subject  # noqa: E402
from .version import MODULE, __version__

__all__ = ["__version__", "MODULE", "Cohort", "Subject"]
