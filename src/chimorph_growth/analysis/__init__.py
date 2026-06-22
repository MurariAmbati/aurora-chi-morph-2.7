"""Advanced analytics: extreme-value tails, PF-age, allometry, conditional centiles."""
from __future__ import annotations

from .allometry import allometric_scaling, conditional_centile
from .brainage import BrainAgeModel, fit_pf_age
from .extremes import TailModel, fit_tail

__all__ = [
    "TailModel", "fit_tail",
    "BrainAgeModel", "fit_pf_age",
    "allometric_scaling", "conditional_centile",
]
