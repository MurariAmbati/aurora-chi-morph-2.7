"""Governance: gates, prohibited scanner (incl. self-suppression), audit, composer."""
from __future__ import annotations

from chimorph_growth.governance import (
    RUO_DISCLAIMER,
    AuditLog,
    compose_subject_emission,
    run_all_gates,
    scan_payload,
)


def _good_state():
    return {
        "schemaVersion": "chimorph-growth/1", "moduleVersion": "2.7", "ruoLabeled": True,
        "model": {"n_subjects": 400, "measures": ["cerebellum_vol"], "validated": True},
        "scores": [{"measure": "cerebellum_vol", "value": 1.0, "z": -0.5, "percentile": 30,
                    "sigma_present": True, "in_support": True, "cell_n": 400}],
        "narrative": [RUO_DISCLAIMER],
        "provenance": {"n_present": 400, "anchored": True},
        "audit": {"replayable": True},
        "invariants": {"synthetic_data_enabled": False, "weights_from_outcomes": False},
    }


def test_gates_pass_on_good_state():
    r = run_all_gates(_good_state())
    assert r.failed == 0


def test_gate_blocks_out_of_support():
    s = _good_state()
    s["scores"][0]["in_support"] = False
    r = run_all_gates(s)
    assert r.failed >= 1
    assert "cerebellum_vol" in r.blocked_outputs


def test_gate_blocks_small_cell():
    s = _good_state()
    s["scores"][0]["cell_n"] = 5
    assert run_all_gates(s).failed >= 1


def test_gate_blocks_synthetic_or_outcome():
    s = _good_state()
    s["invariants"]["synthetic_data_enabled"] = True
    assert run_all_gates(s).failed >= 1


def test_prohibited_catches_clinical_language():
    bad = ["the patient has chiari and needs decompression",
           "this is definitely normal study, nothing to worry about"]
    res = scan_payload(bad)
    assert not res.clean
    rules = {m.rule for m in res.matches}
    assert rules & {"PL-1", "PL-3", "PL-4", "PL-6", "PL-9"}


def test_prohibited_allows_own_disclaimer():
    # the tool's own RUO disclaimer must NOT trip its scanner (no self-suppression)
    assert scan_payload(RUO_DISCLAIMER).clean
    assert scan_payload("this is not a diagnosis").clean
    assert scan_payload("no synthetic subjects contribute to the reported numbers").clean


def test_prohibited_allows_percentile_statements():
    stmt = "Cerebellum volume = 1.05e+05 mm^3: 6th percentile for a 9.0-year-old male (z = -1.54)"
    assert scan_payload(stmt).clean


def test_audit_chain_verifies_and_detects_tamper():
    log = AuditLog()
    log.append("a", {"x": 1})
    log.append("b", {"y": 2})
    assert log.verify()
    log.records[0].summary["x"] = 999       # tamper
    assert not log.verify()


def test_composer_emits_clean(synth_model):
    cm = synth_model.cmss("S", 12.0, "M",
                          {"cerebellum_vol": 120000, "crowding_ratio": 0.86})
    em = compose_subject_emission(cm, synth_model, provenance={"n_present": 240}, audit=AuditLog())
    assert em.allowed
    assert em.prohibited["clean"]
    assert len(em.scores) >= 1


def test_composer_withholds_out_of_support(synth_model):
    # age far outside 6-20 support -> scores withheld, not emitted
    cm = synth_model.cmss("S", 80.0, "M", {"cerebellum_vol": 120000})
    em = compose_subject_emission(cm, synth_model, provenance={"n_present": 240}, audit=AuditLog())
    assert len(em.withheld) >= 1
