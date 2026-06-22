"""Chiari-I posterior-fossa morphometric panel + crowded/spacious subtyping.

Modern CM-I research has moved well past "tonsils > 5 mm" to a multi-parameter
morphometric picture: posterior-fossa bony volume, the **PCF crowdedness index**,
clival/supraocciput length, 4th-ventricle volume, maximal cord displacement, and CSF
hydrodynamics (Furtado/Krishna; Houston/Allen; Front Neurol 2023). Two reproducible
imaging **subtypes** - *crowded* vs *spacious* - carry prognosis (the crowded subtype
has earlier surgery and more syringomyelia; Bordes/Tubbs, PMID 27588590).

This module:

* computes what FreeSurfer ``aseg`` supports (a **volumetric** crowding ratio) and
  places it on the literature scale, while clearly distinguishing it from the
  **areal** PCF crowdedness index (hindbrain area / PCF bony area on midsagittal MRI),
  which needs the bony fossa boundary and therefore **abstains** unless areas are
  supplied;
* assembles a panel of the modern CM-I metrics, marking each as *computed* or
  *abstained (needs CT / phase-contrast / bony landmarks)* with its literature
  reference; and
* gives a literature-anchored **crowded-vs-spacious posterior probability** from where
  a subject sits between the published control and CM-I crowdedness distributions.

RESEARCH USE ONLY: this is descriptive morphometry placed on a literature scale, not a
Chiari diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .literature import LITERATURE


@dataclass
class SubtypeResult:
    p_crowded: float
    p_spacious: float
    label: str
    basis: str

    def to_json(self) -> dict:
        return {"p_crowded": round(self.p_crowded, 3), "p_spacious": round(self.p_spacious, 3),
                "label": self.label, "basis": self.basis}


def _normal_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def crowded_spacious_subtype(pcf_ci: float | None = None,
                             crowding_percentile: float | None = None) -> SubtypeResult:
    """Two-class (crowded vs spacious) posterior.

    Preferred basis: a supplied **areal PCF crowdedness index** scored against the
    published control (66.2 +/- 6.5%) and CM-I (78.6 +/- 6.0%) distributions by a
    two-Gaussian Bayes rule. Fallback basis: the subject's volumetric crowding
    *percentile* within the normative reference (a high percentile leans crowded).
    """
    if pcf_ci is not None:
        ref_c = LITERATURE["pcf_crowdedness_index"]
        lc = _normal_pdf(pcf_ci, ref_c.chiari_mean, ref_c.chiari_sd)     # crowded ~ CM-I
        ls = _normal_pdf(pcf_ci, ref_c.control_mean, ref_c.control_sd)   # spacious ~ control
        p_crowded = float(lc / (lc + ls + 1e-12))
        basis = "areal PCF crowdedness index vs published control/CM-I distributions"
    elif crowding_percentile is not None:
        # map percentile to a crowded leaning (monotone, centred at the 50th)
        from scipy.stats import norm
        z = float(norm.ppf(np.clip(crowding_percentile / 100.0, 1e-4, 1 - 1e-4)))
        p_crowded = float(norm.cdf(z - 0.5))     # mild prior: above-median crowding leans crowded
        basis = "volumetric crowding percentile within the normative reference (areal PCF CI unavailable)"
    else:
        return SubtypeResult(0.5, 0.5, "indeterminate", "no crowdedness input")
    label = "crowded" if p_crowded >= 0.5 else "spacious"
    return SubtypeResult(p_crowded, 1 - p_crowded, label, basis)


def pcf_ci_from_areas(hindbrain_area: float, pcf_area: float) -> dict:
    """Areal PCF crowdedness index from supplied midsagittal areas (mm^2), scored
    against the literature control distribution."""
    if pcf_area <= 0:
        return {"available": False, "reason": "pcf_area must be > 0"}
    ci = 100.0 * hindbrain_area / pcf_area
    ref = LITERATURE["pcf_crowdedness_index"]
    z = ref.zscore_vs_control(ci)
    return {"available": True, "pcf_crowdedness_index": round(ci, 2),
            "z_vs_control": round(z, 2) if z is not None else None,
            "subtype": crowded_spacious_subtype(pcf_ci=ci).to_json(),
            "citation": ref.citation}


@dataclass
class ChiariPanel:
    computed: dict = field(default_factory=dict)     # metric -> {value, percentile, z, literature}
    abstained: dict = field(default_factory=dict)    # metric -> {reason, literature}
    subtype: dict | None = None

    def to_json(self) -> dict:
        return {"computed": self.computed, "abstained": self.abstained, "subtype": self.subtype}


def chiari_panel(model, age: float, sex: str, measures: dict,
                 landmarks: dict | None = None, csf_metrics: dict | None = None,
                 areas: dict | None = None) -> ChiariPanel:
    """Assemble the modern CM-I morphometric panel for a subject.

    ``measures`` are the aseg-derived PF volumes; ``landmarks`` (optional) enable the
    bony skull-base angles + tonsil descent; ``csf_metrics`` (optional) carry
    phase-contrast values; ``areas`` (optional) carry midsagittal hindbrain/PCF areas.
    """
    panel = ChiariPanel()

    # 1. volumetric crowding (aseg-supported) - distinct from areal PCF CI
    if "crowding_ratio" in measures and model.has("crowding_ratio", sex):
        sc = model.score("crowding_ratio", age, sex, measures["crowding_ratio"])
        panel.computed["volumetric_crowding"] = {
            "value": round(measures["crowding_ratio"], 4),
            "percentile": round(sc.percentile, 1), "z": round(sc.z, 2),
            "note": "tissue/(tissue+4V CSF); volumetric analogue, not the areal PCF CI",
        }
    # 4th-ventricle volume (a Houston/Allen significant parameter)
    if "fourth_ventricle_vol" in measures and model.has("fourth_ventricle_vol", sex):
        sc = model.score("fourth_ventricle_vol", age, sex, measures["fourth_ventricle_vol"])
        panel.computed["fourth_ventricle_vol"] = {
            "value": round(measures["fourth_ventricle_vol"], 1),
            "percentile": round(sc.percentile, 1), "z": round(sc.z, 2)}

    # 2. areal PCF crowdedness index - needs midsagittal areas
    if areas and "hindbrain_area" in areas and "pcf_area" in areas:
        panel.computed["pcf_crowdedness_index"] = pcf_ci_from_areas(
            areas["hindbrain_area"], areas["pcf_area"])
    else:
        ref = LITERATURE["pcf_crowdedness_index"]
        panel.abstained["pcf_crowdedness_index"] = {
            "reason": "needs midsagittal hindbrain + PCF bony areas (not in aseg)",
            "literature": ref.to_json()}

    # 3. bony PF volume (needs CT)
    panel.abstained["pcf_bony_volume_ml"] = {
        "reason": "needs CT bony segmentation", "literature": LITERATURE["pcf_bony_volume_ml"].to_json()}

    # 4. tonsillar herniation + skull-base angles (need bony landmarks)
    if landmarks:
        from ..measures.skullbase import skullbase_from_landmarks
        sb = skullbase_from_landmarks(landmarks)
        if sb.available:
            panel.computed["skull_base_angles"] = sb.to_measures()
    else:
        panel.abstained["tonsillar_herniation_mm"] = {
            "reason": "needs bony landmarks (basion/opisthion/dens)",
            "literature": LITERATURE["tonsillar_herniation_mm"].to_json()}

    # 5. CSF hydrodynamics (need phase-contrast MRI)
    if csf_metrics:
        from .csf_flow import score_csf_metrics
        panel.computed["csf_flow"] = score_csf_metrics(csf_metrics)
    else:
        panel.abstained["csf_flow"] = {
            "reason": "needs phase-contrast CSF-flow MRI at the foramen magnum",
            "literature": {k: LITERATURE[k].to_json() for k in
                           ("csf_peak_velocity_cranial", "csf_net_flow_ml")}}

    # subtype from whatever crowdedness signal is available
    ci = panel.computed.get("pcf_crowdedness_index", {}).get("pcf_crowdedness_index")
    pct = panel.computed.get("volumetric_crowding", {}).get("percentile")
    panel.subtype = crowded_spacious_subtype(pcf_ci=ci, crowding_percentile=pct).to_json()
    return panel
