"""CSF hydrodynamics at the foramen magnum (literature-grounded; abstains by default).

Chiari-I is fundamentally a **CSF-flow disorder at the craniocervical junction**, and
the modern imaging axis is phase-contrast / 4D-flow MRI: peak systolic (caudal) and
diastolic (cranial) CSF velocities, net flow per cardiac cycle, and flow-jet
asymmetry. FreeSurfer ``aseg`` carries no flow information, so this arm **abstains**
for structural-only cohorts; when a user supplies phase-contrast-derived metrics it
scores them against the published control distribution (Front Neurol 2023): cranial
PVmax 8.29 +/- 2.5, caudal NVmax -7.67 +/- 3.0 cm/s, net flow 4.05 +/- 2.5 ml, with
CM-I shifted to higher peak velocity and lower net flow.
"""
from __future__ import annotations

from .literature import LITERATURE

_METRIC_MAP = {
    "peak_velocity_cranial": "csf_peak_velocity_cranial",
    "peak_velocity_caudal": "csf_peak_velocity_caudal",
    "net_flow": "csf_net_flow_ml",
}


def score_csf_metrics(metrics: dict) -> dict:
    """Score supplied CSF-flow metrics against the literature control distribution.

    ``metrics`` keys: ``peak_velocity_cranial`` (cm/s), ``peak_velocity_caudal``
    (cm/s, negative), ``net_flow`` (ml). Returns per-metric z vs control and a
    crude CM-I-likeness flag (toward the CM-I mean)."""
    out = {"available": True, "metrics": {}}
    for key, lit_key in _METRIC_MAP.items():
        if key not in metrics:
            continue
        ref = LITERATURE[lit_key]
        v = float(metrics[key])
        z = ref.zscore_vs_control(v)
        # closer to CM-I mean than control mean?
        cmi_like = None
        if ref.chiari_mean is not None and ref.control_mean is not None:
            cmi_like = abs(v - ref.chiari_mean) < abs(v - ref.control_mean)
        out["metrics"][key] = {
            "value": v, "unit": ref.unit, "z_vs_control": round(z, 2) if z is not None else None,
            "cm1_leaning": cmi_like, "citation": ref.citation}
    return out


def csf_flow_available_for_aseg() -> bool:
    """aseg has no flow data -> the arm abstains."""
    return False
