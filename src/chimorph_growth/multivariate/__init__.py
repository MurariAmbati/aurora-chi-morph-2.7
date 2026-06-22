"""Multivariate normative analysis: Mahalanobis abnormality + deviation patterns."""
from __future__ import annotations

from .joint import (
    MultivariateNormative,
    deviation_modes,
    fit_multivariate,
)

__all__ = ["MultivariateNormative", "fit_multivariate", "deviation_modes"]
