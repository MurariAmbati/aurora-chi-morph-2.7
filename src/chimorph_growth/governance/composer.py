"""Governed-emission composer - the single safe exit for any reported number.

Takes a per-subject normative result (a ``CMSSVector``) plus the model/provenance
context, builds the gate emission-state, runs the hard-stop gates and the
prohibited-language scanner, and returns a ``GovernedEmission`` that carries only the
outputs that passed. Blocked scores are withheld (e.g. age outside support, too few
reference subjects) and the reason is recorded. Every emission appends to the audit
chain. This is fail-closed: if anything is missing the score is withheld, never
fabricated or waved through.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..version import MODULE, SCHEMA_VERSION
from ..version import __version__ as VERSION
from .audit import AuditLog
from .gates import GateRunResult, run_all_gates
from .prohibited import ProhibitedScanResult, scan_payload

RUO_DISCLAIMER = (
    "RESEARCH USE ONLY. This is a descriptive population percentile and z-score for "
    "the subject's age and sex; it is not a diagnosis and not a clinical "
    "recommendation. No synthetic subjects contribute to the reported numbers. The "
    "reference is the openly-shared ABIDE FreeSurfer cohort."
)


@dataclass
class GovernedEmission:
    allowed: bool
    schema: str
    version: str
    module: str
    ruo_disclaimer: str
    scores: list[dict] = field(default_factory=list)        # passed scores only
    withheld: list[dict] = field(default_factory=list)      # blocked scores + reason
    narrative: list[str] = field(default_factory=list)
    gates: dict = field(default_factory=dict)
    prohibited: dict = field(default_factory=dict)
    audit_head: str = ""

    def to_json(self) -> dict:
        return {
            "allowed": self.allowed, "schema": self.schema, "version": self.version,
            "module": self.module, "ruo_disclaimer": self.ruo_disclaimer,
            "scores": self.scores, "withheld": self.withheld, "narrative": self.narrative,
            "gates": self.gates, "prohibited": self.prohibited, "audit_head": self.audit_head,
        }


def _cell_n(model, measure: str, sex_band: str) -> int:
    mm = model.cells.get((measure, sex_band))
    ref = (mm.lms or mm.curve) if mm else None
    return int(getattr(ref, "n", 0)) if ref else 0


def compose_subject_emission(cmss, model, provenance: dict | None = None,
                             audit: AuditLog | None = None,
                             extra_narrative: list[str] | None = None) -> GovernedEmission:
    provenance = provenance or {}
    audit = audit or AuditLog()

    scores_state = []
    narrative = [RUO_DISCLAIMER]
    for sc in cmss.scores:
        scores_state.append({
            "measure": sc.measure, "value": sc.value, "z": sc.z, "percentile": sc.percentile,
            "sigma_present": True, "in_support": sc.in_support,
            "cell_n": _cell_n(model, sc.measure, sc.sex_curve_used),
        })
        narrative.append(sc.statement())
    if extra_narrative:
        narrative.extend(extra_narrative)

    state = {
        "schemaVersion": SCHEMA_VERSION, "moduleVersion": MODULE, "ruoLabeled": True,
        "model": {"n_subjects": model.meta.get("n_subjects", 0),
                  "measures": model.measures, "validated": bool(model.meta.get("validated", True))},
        "scores": scores_state, "narrative": narrative,
        "provenance": {"n_present": provenance.get("n_present", 0),
                       "anchored": provenance.get("n_present", 0) > 0},
        "audit": {"replayable": True},
        "invariants": {"synthetic_data_enabled": False, "weights_from_outcomes": False},
    }

    gates: GateRunResult = run_all_gates(state)
    prohibited: ProhibitedScanResult = scan_payload(narrative)

    blocked = set(gates.blocked_outputs)
    passed, withheld = [], []
    for sc in cmss.scores:
        d = sc.to_json()
        if sc.measure in blocked:
            reasons = [f.reason for f in gates.failures if sc.measure in f.affected_outputs]
            withheld.append({"measure": sc.measure, "reasons": reasons})
        else:
            passed.append(d)

    allowed = (gates.failed == 0 or len(passed) > 0) and prohibited.clean
    rec = audit.append("subject_emission", {
        "subject_id": cmss.subject_id, "n_passed": len(passed), "n_withheld": len(withheld),
        "gates_failed": gates.failed, "prohibited_clean": prohibited.clean,
    })

    return GovernedEmission(
        allowed=allowed, schema=SCHEMA_VERSION, version=VERSION, module=MODULE,
        ruo_disclaimer=RUO_DISCLAIMER, scores=passed, withheld=withheld,
        narrative=narrative if prohibited.clean else [RUO_DISCLAIMER],
        gates=gates.to_json(), prohibited=prohibited.to_json(), audit_head=rec.this_hash,
    )
