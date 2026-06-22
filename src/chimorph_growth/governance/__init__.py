"""Governance: prohibited-language scanner, hard-stop gates, audit chain, composer."""
from __future__ import annotations

from .audit import AuditLog, AuditRecord
from .composer import RUO_DISCLAIMER, GovernedEmission, compose_subject_emission
from .gates import GATES, GateRunResult, GateVerdict, run_all_gates
from .prohibited import ProhibitedScanResult, scan_payload

__all__ = [
    "scan_payload", "ProhibitedScanResult",
    "run_all_gates", "GATES", "GateVerdict", "GateRunResult",
    "AuditLog", "AuditRecord",
    "compose_subject_emission", "GovernedEmission", "RUO_DISCLAIMER",
]
