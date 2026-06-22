"""Shared fixtures.

Fast unit tests run on a small *synthetic* cohort generated from a known curve.
That synthetic data tests the code only - it is never routed through the governed
emission path as if it were real (the real-data-only invariant applies to reported
numbers, not to test fixtures). Real-data tests are marked ``realdata`` and skip
automatically when the ABIDE cohort is not on disk.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimorph_growth.data.cohort import Cohort, Subject

SAMPLE_ASEG = """\
# Title Segmentation Statistics
# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1100000.0, mm^3
# Measure IntraCranialVol, ICV, Intracranial Volume, 1500000.0, mm^3
# ColHeaders Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax normRange
  1   4   6541   6541.0  Left-Lateral-Ventricle   22.3  14.2  0  71  71
  3   7  13968  13968.0  Left-Cerebellum-White-Matter   88.8  6.3  44 108 64
  4   8  64429  64429.0  Left-Cerebellum-Cortex   62.6  8.8  20 105 85
 10  15   1174   1174.0  4th-Ventricle   20.9  11.8  0 55 55
 11  16  24188  24188.0  Brain-Stem   86.1  9.7  37 135 98
 14  24    691    691.0  CSF   37.5  11.7  7 69 62
 21  46  15375  15375.0  Right-Cerebellum-White-Matter   85.7  6.4  41 109 68
 22  47  65731  65731.0  Right-Cerebellum-Cortex   60.7  8.5  16 91 75
"""


def make_synthetic_cohort(n=240, seed=0) -> Cohort:
    """Cohort with a known cerebellum growth curve + heteroscedastic noise + a real
    site offset, across 3 sites and both sexes."""
    rng = np.random.default_rng(seed)
    sites = ["S1", "S2", "S3"]
    site_offset = {"S1": 0.0, "S2": 4000.0, "S3": -3000.0}
    co = Cohort()
    for i in range(n):
        age = float(rng.uniform(6, 20))
        sex = "M" if rng.random() < 0.6 else "F"
        site = sites[i % 3]
        # cerebellum: logistic-ish growth, larger in males, with site effect + noise
        mu = 90000 + 40000 / (1 + np.exp(-0.4 * (age - 10))) + (3000 if sex == "M" else 0)
        cer = mu + site_offset[site] + rng.normal(0, 6000)
        bst = 18000 + 400 * age + (800 if sex == "M" else 0) + rng.normal(0, 1500)
        v4 = max(800 + rng.normal(0, 400), 100)
        tissue = cer + bst
        contents = tissue + v4
        co.add(Subject(
            subject_id=f"SUBJ{i:03d}", age_years=age, sex=sex, site=site,
            dx_group="control",
            measures={
                "cerebellum_vol": cer, "brainstem_vol": bst, "fourth_ventricle_vol": v4,
                "pf_tissue_vol": tissue, "pf_contents_vol": contents,
                "crowding_ratio": tissue / contents,
            },
            source="synthetic_test", anchor=f"/synthetic/SUBJ{i:03d}/aseg.stats",
        ))
    co.notes.append("synthetic test cohort (not a real reference)")
    return co


@pytest.fixture(scope="session")
def synth_cohort():
    return make_synthetic_cohort()


@pytest.fixture(scope="session")
def synth_model(synth_cohort):
    from chimorph_growth.model.normative import fit_normative_model
    m = fit_normative_model(synth_cohort, fit_quantile=True)
    m.meta["n_subjects"] = len(synth_cohort)
    return m


def _real_cohort_available() -> bool:
    from chimorph_growth.data.fetch import status
    return status("abide_i").present


@pytest.fixture(scope="session")
def real_cohort():
    if not _real_cohort_available():
        pytest.skip("ABIDE cohort not on disk (run scripts/fetch_abide.py)")
    from chimorph_growth.data.abide import build_cohort
    return build_cohort("abide_i", controls_only=True).filter(age_max=22)


requires_real = pytest.mark.skipif(not _real_cohort_available(),
                                   reason="ABIDE cohort not on disk")
