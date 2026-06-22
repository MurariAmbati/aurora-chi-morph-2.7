"""CHI-MORPH 2.7 hard-stop gates.

Each gate is a pure predicate over an emission-state dict; a failing gate marks
specific outputs unavailable and blocks emission. Conservative by design: the tool
withholds a percentile it cannot stand behind (too few reference subjects, age
outside support, missing uncertainty) rather than emit a confident-looking number.

Emission-state dict::

  {
    "schemaVersion": str, "moduleVersion": str, "ruoLabeled": bool,
    "model": {"n_subjects": int, "measures": [str], "validated": bool},
    "scores": [{"measure": str, "value": float, "z": float, "percentile": float,
                "sigma_present": bool, "in_support": bool, "cell_n": int}],
    "narrative": [str, ...],
    "provenance": {"n_present": int, "anchored": bool},
    "audit": {"replayable": bool},
    "invariants": {"synthetic_data_enabled": bool, "weights_from_outcomes": bool},
  }
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

MIN_CELL_N = 40            # minimum reference subjects for a (measure, sex) cell


@dataclass
class GateVerdict:
    gate: str
    passed: bool
    reason: str
    affected_outputs: list[str] = field(default_factory=list)
    spec_ref: str = ""


GateFn = Callable[[dict], GateVerdict]


def _ok(gate: str, spec: str) -> GateVerdict:
    return GateVerdict(gate, True, "ok", [], spec)


def _fail(gate: str, spec: str, reason: str, affected: list[str]) -> GateVerdict:
    return GateVerdict(gate, False, reason, affected, spec)


def _score_names(s: dict) -> list[str]:
    return [sc.get("measure", "?") for sc in s.get("scores", [])]


def g1_real_reference(s: dict) -> GateVerdict:
    m = s.get("model", {})
    n = m.get("n_subjects", 0)
    return _ok("G1", "2.7") if n and n >= 20 else _fail("G1", "2.7", f"reference cohort too small (n={n})", _score_names(s))


def g2_ruo_labeled(s: dict) -> GateVerdict:
    return _ok("G2", "RUO") if s.get("ruoLabeled") else _fail("G2", "RUO", "emission not RUO-labeled", _score_names(s))


def g3_uncertainty_present(s: dict) -> GateVerdict:
    bad = []
    for sc in s.get("scores", []):
        if not sc.get("sigma_present", False):
            bad.append(sc.get("measure", "?"))
        elif not (math.isfinite(sc.get("z", float("nan"))) and math.isfinite(sc.get("percentile", float("nan")))):
            bad.append(sc.get("measure", "?"))
    return _ok("G3", "2.7") if not bad else _fail("G3", "2.7", "score missing finite z/percentile/sigma", bad)


def g4_age_in_support(s: dict) -> GateVerdict:
    """A percentile reported for an age outside the reference support (+margin) is
    an extrapolation; block that specific score's percentile."""
    out = [sc.get("measure", "?") for sc in s.get("scores", []) if not sc.get("in_support", True)]
    return _ok("G4", "2.7") if not out else _fail("G4", "2.7", "age outside reference support", out)


def g5_cell_sample_size(s: dict) -> GateVerdict:
    small = [sc.get("measure", "?") for sc in s.get("scores", [])
             if sc.get("cell_n", 0) < MIN_CELL_N]
    return _ok("G5", "2.7") if not small else _fail("G5", "2.7", f"reference cell < {MIN_CELL_N} subjects", small)


def g6_no_outcome_target(s: dict) -> GateVerdict:
    inv = s.get("invariants", {})
    if inv.get("weights_from_outcomes", False):
        return _fail("G6", "RUO", "model claims weights learned from outcomes", _score_names(s))
    return _ok("G6", "RUO")


def g7_no_synthetic_reported(s: dict) -> GateVerdict:
    inv = s.get("invariants", {})
    if inv.get("synthetic_data_enabled", False):
        return _fail("G7", "RUO", "synthetic data flagged enabled for reported numbers", _score_names(s))
    return _ok("G7", "RUO")


def g8_versioned(s: dict) -> GateVerdict:
    return _ok("G8", "RUO") if s.get("schemaVersion") and s.get("moduleVersion") \
        else _fail("G8", "RUO", "missing schema/module version", _score_names(s))


def g9_audit_replayable(s: dict) -> GateVerdict:
    a = s.get("audit", {})
    p = s.get("provenance", {})
    return _ok("G9", "audit") if a.get("replayable") and p.get("anchored") \
        else _fail("G9", "audit", "audit not replayable or provenance not anchored", _score_names(s))


GATES: list[GateFn] = [
    g1_real_reference, g2_ruo_labeled, g3_uncertainty_present, g4_age_in_support,
    g5_cell_sample_size, g6_no_outcome_target, g7_no_synthetic_reported,
    g8_versioned, g9_audit_replayable,
]


@dataclass
class GateRunResult:
    total_gates: int
    passed: int
    failed: int
    failures: list[GateVerdict]
    blocked_outputs: list[str]

    def to_json(self) -> dict:
        return {
            "total_gates": self.total_gates, "passed": self.passed, "failed": self.failed,
            "failures": [{"gate": f.gate, "reason": f.reason, "affected": f.affected_outputs}
                         for f in self.failures],
            "blocked_outputs": self.blocked_outputs,
        }


def run_all_gates(s: dict) -> GateRunResult:
    verdicts = [g(s) for g in GATES]
    failures = [v for v in verdicts if not v.passed]
    blocked: list[str] = []
    seen = set()
    for f in failures:
        for o in f.affected_outputs:
            if o not in seen:
                seen.add(o)
                blocked.append(o)
    return GateRunResult(len(GATES), len(verdicts) - len(failures), len(failures), failures, blocked)
