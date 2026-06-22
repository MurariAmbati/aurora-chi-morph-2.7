"""Literature-derived reference values for posterior-fossa / Chiari morphometry.

These are **published constants** (group means +/- SD from peer-reviewed studies),
not fabricated data. They are used as *priors* and cross-checks - to place a measured
value on a literature scale, and to mark which modern metrics this tool can compute
from its inputs versus which it must abstain on (e.g. CSF flow needs phase-contrast
MRI). Every entry carries its citation. This mirrors the literature-prior pattern used
in CHI-MORPH 2.3.

Sources:
* Furtado/Krishna-type PCF crowdedness work; the consolidated values here follow the
  multimodal CM-I study: posterior-fossa bony volume, PCF crowdedness index, tonsillar
  herniation, CSF peak velocity and net flow (Frontiers in Neurology 2023,
  doi:10.3389/fneur.2023.1069861; PMID 36891476).
* Two-subtype (crowded vs spacious) CM-I distinction: Bordes/Tubbs et al.,
  doi:10.1016/j.wneu.2016.08.072 (PMID 27588590).
* Automated PCF volumetry by atlas-based MRI: Bagci/Lee et al., AJNR 2013;34:1758
  (PMID 23681361).
* Semi-automated 26-parameter cerebellar morphometry: clival + supraocciput length,
  PCF crowdedness, normalised PCF volume, 4th-ventricle volume, maximal cord
  displacement (Houston/Allen et al.).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LitRef:
    metric: str
    unit: str
    control_mean: float | None
    control_sd: float | None
    chiari_mean: float | None
    chiari_sd: float | None
    threshold: float | None
    higher_in_chiari: bool
    citation: str
    note: str = ""

    def zscore_vs_control(self, value: float) -> float | None:
        if self.control_mean is None or not self.control_sd:
            return None
        return (value - self.control_mean) / self.control_sd

    def to_json(self) -> dict:
        return {
            "metric": self.metric, "unit": self.unit,
            "control": [self.control_mean, self.control_sd],
            "chiari": [self.chiari_mean, self.chiari_sd],
            "threshold": self.threshold, "higher_in_chiari": self.higher_in_chiari,
            "citation": self.citation, "note": self.note,
        }


# Published reference values. control_sd here are the reported standard *deviations*
# (converted from SEM x sqrt(n) where the source reported SEM); treat as priors.
LITERATURE: dict[str, LitRef] = {
    "pcf_crowdedness_index": LitRef(
        "PCF crowdedness index", "%", 66.16, 6.5, 78.64, 6.0, None, True,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "PCF CI = hindbrain area (cerebellum + brainstem, ex-herniated tonsils) / PCF area x100 on midsagittal MRI."),
    "pcf_bony_volume_ml": LitRef(
        "PCF bony volume", "ml", 158.01, 25.0, 129.46, 30.0, None, False,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "3D CT reconstruction (threshold 850-1250 HU). Smaller in CM-I."),
    "tonsillar_herniation_mm": LitRef(
        "Tonsillar herniation below McRae line", "mm", 0.0, 2.0, 9.85, 5.5, 5.0, True,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "Distance of lowermost tonsil below McRae line; diagnostic threshold > 5 mm."),
    "csf_peak_velocity_cranial": LitRef(
        "CSF peak velocity (cranial, PVmax)", "cm/s", 8.29, 2.5, 9.87, 3.2, None, True,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "Phase-contrast MRI at the foramen magnum; requires CSF-flow imaging."),
    "csf_peak_velocity_caudal": LitRef(
        "CSF peak velocity (caudal, NVmax)", "cm/s", -7.67, 3.0, -10.05, 3.0, None, True,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "Phase-contrast MRI; magnitude larger (more negative) in CM-I."),
    "csf_net_flow_ml": LitRef(
        "CSF net flow per cycle", "ml", 4.05, 2.5, 1.01, 1.5, None, False,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "Net CSF volume per cardiac cycle; reduced in CM-I."),
    "vaquero_index": LitRef(
        "Vaquero index (syrinx)", "%", 0.0, 0.0, 64.79, 20.0, None, True,
        "Front Neurol 2023;14:1069861 (PMID 36891476)",
        "Greatest syrinx diameter / cord diameter; only meaningful when a syrinx is present."),
}


def get_reference(metric: str) -> LitRef | None:
    return LITERATURE.get(metric)


def literature_catalog() -> dict:
    return {k: v.to_json() for k, v in LITERATURE.items()}
