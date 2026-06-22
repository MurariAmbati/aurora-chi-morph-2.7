"""Skull-base / cranio-vertebral angle arm (landmark-based; abstains for aseg-only).

The clinically meaningful posterior-fossa *bony* angles -- the clivo-axial angle,
Wackenheim's clival-line relationship, and Boogard's angle -- are defined by
osseous landmarks (basion, opisthion, the clivus, and the odontoid/dens). These
cannot be recovered from a FreeSurfer ``aseg`` segmentation, which does not contain
bone. This module therefore:

* computes the real angles from a 3-D landmark dictionary when one is supplied
  (e.g. from the CHI-MORPH 2.1 landmark pipeline run on raw T1w/CT), and
* reports ``available=False`` and abstains for any aseg-derived subject, so the
  normative layer never invents a skull-base-angle distribution it has no data for.

Landmark dictionary keys (world-space mm, RAS): ``basion``, ``opisthion``,
``dens_tip``, ``clivus_top`` (dorsum sellae / superior clivus), ``clivus_base``
(inferior clivus near basion). Each value is an (x, y, z) tuple.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REQUIRED_LANDMARKS = ("basion", "opisthion", "dens_tip", "clivus_top", "clivus_base")


@dataclass
class SkullBaseAngles:
    clivo_axial_angle: float | None     # degrees; normal ~150-180
    boogard_angle: float | None         # degrees; normal ~120-136
    wackenheim_offset_mm: float | None  # signed distance of dens tip to clival line; >0 = above line
    available: bool
    note: str = ""

    def to_measures(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.clivo_axial_angle is not None:
            out["clivo_axial_angle"] = self.clivo_axial_angle
        if self.boogard_angle is not None:
            out["boogard_angle"] = self.boogard_angle
        if self.wackenheim_offset_mm is not None:
            out["wackenheim_offset_mm"] = self.wackenheim_offset_mm
        return out


def _v(p) -> np.ndarray:
    return np.asarray(p, dtype=float)


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    c = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(c))


def skullbase_from_landmarks(landmarks: dict) -> SkullBaseAngles:
    """Compute the cranio-vertebral angles from a real landmark dictionary."""
    missing = [k for k in REQUIRED_LANDMARKS if k not in landmarks]
    if missing:
        return SkullBaseAngles(None, None, None, available=False,
                               note=f"missing landmarks: {missing}")
    basion = _v(landmarks["basion"])
    opisthion = _v(landmarks["opisthion"])
    dens_tip = _v(landmarks["dens_tip"])
    clivus_top = _v(landmarks["clivus_top"])
    clivus_base = _v(landmarks["clivus_base"])

    # Clivus line (base -> top) and the McRae line (basion -> opisthion = foramen magnum).
    clivus = clivus_top - clivus_base
    mcrae = opisthion - basion
    # Posterior axial line approximated by the odontoid axis (dens tip -> clivus base
    # region projected onto the cranio-caudal axis): use dens_tip -> basion as the
    # upper-cervical reference vector (a standard CXA construction reference).
    axis = dens_tip - basion

    # Clivo-axial angle: angle between clivus line and the odontoid/axial line. The
    # supplement convention puts the normal range ~150-180 deg.
    raw = _angle_deg(clivus, axis)
    cxa = 180.0 - raw if not math.isnan(raw) else None

    # Boogard's angle: clivus plane vs the foramen-magnum (McRae) line.
    boog = _angle_deg(-clivus, mcrae)
    boog = boog if not math.isnan(boog) else None

    # Wackenheim: signed perpendicular distance of the dens tip from the clival line
    # (extended). Positive => dens tip lies above/behind the clival line (abnormal).
    line_dir = clivus / (np.linalg.norm(clivus) + 1e-9)
    rel = dens_tip - clivus_base
    proj = rel - np.dot(rel, line_dir) * line_dir
    # sign by the McRae-line normal component (anterior-posterior)
    sign = math.copysign(1.0, float(np.dot(proj, mcrae)) or 1.0)
    wack = sign * float(np.linalg.norm(proj))

    return SkullBaseAngles(
        clivo_axial_angle=cxa, boogard_angle=boog, wackenheim_offset_mm=wack,
        available=True, note="computed from supplied landmarks",
    )


def skullbase_available_for_aseg() -> bool:
    """aseg-derived cohorts carry no bone landmarks -> the arm abstains."""
    return False
