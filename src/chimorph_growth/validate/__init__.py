"""Validation: closed-form oracles, centile calibration, cross-validation, agreement."""
from __future__ import annotations

from .battery import method_agreement, run_battery
from .calibration import CalibrationResult, calibrate_centiles
from .crossval import CVResult, kfold_r2, leave_site_out
from .oracles import OracleResult, run_oracles

__all__ = [
    "run_battery", "method_agreement",
    "calibrate_centiles", "CalibrationResult",
    "kfold_r2", "leave_site_out", "CVResult",
    "run_oracles", "OracleResult",
]
