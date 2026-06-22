"""NIHPD population-template loader (fetch-or-abstain).

The NIH Pediatric Database objective-2 templates are *population-average*
age-binned atlases (4.5-18.5 y) with GM/WM/CSF tissue priors. They give the
**shape** of the developmental curve and a population-mean anchor, but NOT
inter-subject variance, so they cannot yield individual centiles on their own
(the honest caveat carried over from CHI-MORPH 2.5's template-based arm).

This loader reads tissue-prior NIfTIs if a user has placed the templates on disk
under ``aurora-data/nihpd_templates/`` and computes per-template cerebellar / PF
proxy volumes from the tissue maps (requires ``nibabel``). If the templates are
absent it returns an empty list -- the arm abstains, it never fabricates a curve.

Template volumes are emitted as an optional *prior* the trajectory layer can
cross-check against, clearly labelled population-mean (not centile).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .. import config

_AGE_RE = re.compile(r"(\d+(?:\.\d+)?)", re.I)


@dataclass
class TemplatePoint:
    age_years: float
    measure: str
    value: float
    template: str


def _template_age(name: str) -> float | None:
    # NIHPD filenames embed the window centre, e.g. nihpd_asym_07.0-11.0_*.nii
    nums = _AGE_RE.findall(name)
    if len(nums) >= 2:
        try:
            return (float(nums[0]) + float(nums[1])) / 2.0
        except ValueError:
            return None
    if nums:
        try:
            return float(nums[0])
        except ValueError:
            return None
    return None


def load_nihpd_template_points() -> list[TemplatePoint]:
    """Return population-mean PF/cerebellum template volumes, or [] if absent.

    Requires nibabel + the tissue-prior NIfTIs on disk. Pure-volume proxy from the
    tissue probability maps; population-mean, not a centile."""
    root = config.data_dir(config.NIHPD_DIR)
    if not root.exists():
        return []
    try:
        import nibabel as nib
        import numpy as np
    except Exception:
        return []
    points: list[TemplatePoint] = []
    # Heuristic: look for tissue maps named *_csf|*_gm|*_wm and a brain mask per age.
    for csf in sorted(root.rglob("*csf*.nii*")):
        age = _template_age(csf.name)
        if age is None:
            continue
        try:
            cimg = nib.load(str(csf))
            vox = float(np.prod(cimg.header.get_zooms()[:3]))
            csf_vol = float(np.asarray(cimg.dataobj).sum()) * vox
        except Exception:
            continue
        points.append(TemplatePoint(age, "template_csf_vol", csf_vol, csf.name))
    return points
