"""Posterior-fossa morphometric measures derived from FreeSurfer ``aseg`` volumes.

What ``aseg`` can and cannot give us (stated honestly, because the naming matters):

* **Exact** from the segmentation: cerebellar grey+white volume, brain-stem
  volume, fourth-ventricle volume, segmentation-wide CSF, and eTIV (head size).
* **NOT available** from ``aseg``: the bony posterior-fossa boundary (clivus,
  occiput, foramen magnum). FreeSurfer does not segment bone, so a *true* osseous
  PF volume and the skull-base angles (clivo-axial, Wackenheim, Boogard) cannot be
  computed from these derivatives. They are handled by a separate arm
  (``measures/skullbase.py``) that operates on raw T1w landmarks and abstains for
  aseg-only cohorts.

We therefore report a **PF-contents volume** (the neural + fourth-ventricular CSF
that occupies the fossa) rather than an osseous PF volume, and a **crowding ratio**
defined as the neural-tissue fraction of those contents -- a higher value means
the fossa contents are more tissue-dominated (more crowded), the volumetric analogue
of the radiological "crowded posterior fossa".

All measures are in mm^3 unless they are dimensionless ratios. Fraction-of-eTIV
variants remove head size so that a small-headed young child and a large-headed
adolescent are compared on shape, not scale.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..data.aseg import AsegStats

# FreeSurfer aseg structure names contributing to each compartment.
_CEREBELLUM = [
    "Left-Cerebellum-White-Matter", "Left-Cerebellum-Cortex",
    "Right-Cerebellum-White-Matter", "Right-Cerebellum-Cortex",
]
_BRAINSTEM = ["Brain-Stem"]
_FOURTH = ["4th-Ventricle"]
_CSF = ["CSF"]


@dataclass(frozen=True)
class MeasureSpec:
    key: str
    label: str
    unit: str
    higher_is_more_crowded: bool   # orientation note for the report layer
    description: str


# The normative measures this module models. Keep keys stable: they are the
# column names in the cohort table and the bundle.
MEASURES: dict[str, MeasureSpec] = {
    "cerebellum_vol": MeasureSpec(
        "cerebellum_vol", "Cerebellum volume", "mm^3", False,
        "Total cerebellar grey + white volume (L+R cortex + WM)."),
    "brainstem_vol": MeasureSpec(
        "brainstem_vol", "Brain-stem volume", "mm^3", False,
        "Brain-stem segmentation volume."),
    "fourth_ventricle_vol": MeasureSpec(
        "fourth_ventricle_vol", "Fourth-ventricle volume", "mm^3", False,
        "Fourth-ventricle CSF volume (a fossa CSF compartment)."),
    "pf_contents_vol": MeasureSpec(
        "pf_contents_vol", "PF-contents volume", "mm^3", False,
        "Cerebellum + brain-stem + fourth ventricle (neural + 4V CSF occupying the fossa). "
        "Not an osseous PF volume (bone is not segmented)."),
    "pf_tissue_vol": MeasureSpec(
        "pf_tissue_vol", "PF neural-tissue volume", "mm^3", False,
        "Cerebellum + brain-stem (neural tissue only)."),
    "crowding_ratio": MeasureSpec(
        "crowding_ratio", "PF crowding ratio", "ratio", True,
        "Neural-tissue fraction of PF contents = tissue / (tissue + 4th ventricle). "
        "Higher = contents more tissue-dominated (more crowded)."),
    "cerebellum_frac": MeasureSpec(
        "cerebellum_frac", "Cerebellum / eTIV", "ratio", False,
        "Cerebellum volume normalised by estimated total intracranial volume."),
    "pf_contents_frac": MeasureSpec(
        "pf_contents_frac", "PF-contents / eTIV", "ratio", False,
        "PF-contents volume normalised by eTIV (head-size-adjusted fossa burden)."),
}

# Measures requiring eTIV; abstain for a subject lacking it.
_NEEDS_ETIV = {"cerebellum_frac", "pf_contents_frac"}


def _sum(stats: AsegStats, names: list[str]) -> float | None:
    vals = [stats.vol(n) for n in names]
    if any(v is None for v in vals):
        return None
    return float(sum(vals))


def derive_pf_measures(stats: AsegStats) -> dict[str, float]:
    """Compute every PF measure that the subject's aseg supports. Missing inputs
    -> that measure is simply absent (fetch-or-abstain at the measure level)."""
    out: dict[str, float] = {}

    cerebellum = _sum(stats, _CEREBELLUM)
    brainstem = _sum(stats, _BRAINSTEM)
    fourth = _sum(stats, _FOURTH)
    etiv = stats.etiv
    # Plausibility guard: a human intracranial volume is ~0.7-2.5 L. FreeSurfer
    # occasionally writes a corrupt ICV (e.g. ~9000 mm^3), which would make the
    # eTIV-normalised fractions explode (frac ~ 14) and wreck the normative fit.
    # Treat an out-of-range eTIV as absent -> the fraction measures abstain.
    if etiv is not None and not (700_000.0 <= etiv <= 2_500_000.0):
        etiv = None

    if cerebellum is not None:
        out["cerebellum_vol"] = cerebellum
    if brainstem is not None:
        out["brainstem_vol"] = brainstem
    if fourth is not None:
        out["fourth_ventricle_vol"] = fourth

    if cerebellum is not None and brainstem is not None:
        tissue = cerebellum + brainstem
        out["pf_tissue_vol"] = tissue
        if fourth is not None:
            contents = tissue + fourth
            out["pf_contents_vol"] = contents
            # crowding ratio: tissue fraction of contents in (0, 1]
            if contents > 0:
                out["crowding_ratio"] = tissue / contents
            if etiv and etiv > 0:
                out["pf_contents_frac"] = contents / etiv
    if cerebellum is not None and etiv and etiv > 0:
        out["cerebellum_frac"] = cerebellum / etiv
    # eTIV is exposed as a covariate (for allometry / PF-age), but is deliberately
    # NOT in MEASURES, so it is never itself centile-modelled.
    if etiv and etiv > 0:
        out["etiv"] = float(etiv)
    return out


def measure_keys() -> list[str]:
    return list(MEASURES.keys())
