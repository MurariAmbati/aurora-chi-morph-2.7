"""Per-subject normative report card (text + JSON).

Renders a governed emission as a compact, human-readable card: the age/sex context,
each measure's percentile and z with its centile band, the multivariate summary
(mean/max |z|), and the RUO disclaimer. The card never contains a measure the
governance layer withheld.
"""
from __future__ import annotations

from ..governance.composer import GovernedEmission
from ..zscore.score import _ordinal


def render_card_text(emission: GovernedEmission, cmss=None, subject_id: str = "",
                     multivariate=None, pf_age=None) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("CHI-MORPH 2.7  -  Pediatric posterior-fossa normative report")
    lines.append("RESEARCH USE ONLY - not a diagnosis, not a clinical recommendation")
    lines.append("=" * 70)
    if cmss is not None:
        sexword = {"M": "male", "F": "female"}.get(cmss.sex, "subject")
        lines.append(f"Subject: {cmss.subject_id or subject_id}   "
                     f"age {cmss.age_years:.1f} y   {sexword}")
        lines.append(f"Univariate spread: mean|z| = {cmss.mean_abs_z:.2f}, "
                     f"max|z| = {cmss.max_abs_z:.2f}")
        if cmss.extreme_measures():
            lines.append(f"Tail measures (|z|>2, descriptive only): {', '.join(cmss.extreme_measures())}")
    if multivariate and multivariate.get("available"):
        lines.append(f"Integrated multivariate position (Mahalanobis D={multivariate['mahalanobis_d']:.2f}): "
                     f"{_ordinal(round(multivariate['chi2_percentile']))} percentile of the joint reference "
                     f"(k={multivariate['k']} measures)")
    if pf_age:
        rel = pf_age.get("reliability", "")
        relstr = f", reliability {rel} (CV R2={pf_age.get('cv_r2')})" if rel else ""
        lines.append(f"PF-age: {pf_age['pf_age']:.1f} y vs chronological "
                     f"{pf_age['chronological_age']:.1f} y  (gap {pf_age['pf_age_gap']:+.1f} y{relstr})")
    lines.append("-" * 70)
    for sc in emission.scores:
        band = " | ".join(f"P{c}={sc['centile_band'][str(c)]:.4g}"
                          for c in (3, 50, 97) if str(c) in sc["centile_band"])
        lines.append(sc["statement"])
        cross = []
        if sc.get("percentile_shash") is not None:
            cross.append(f"SHASH {sc['percentile_shash']:.0f}")
        if sc.get("percentile_quantile") is not None:
            cross.append(f"quantile {sc['percentile_quantile']:.0f}")
        extra = f"  [cross-check: {', '.join(cross)}]" if cross else ""
        if band:
            lines.append(f"      reference: {band}{extra}")
    if emission.withheld:
        lines.append("-" * 70)
        lines.append("Withheld (governance):")
        for w in emission.withheld:
            lines.append(f"  - {w['measure']}: {'; '.join(w['reasons'])}")
    lines.append("-" * 70)
    lines.append(emission.ruo_disclaimer)
    lines.append(f"audit: {emission.audit_head[:16]}   gates: {emission.gates['passed']}/"
                 f"{emission.gates['passed'] + emission.gates['failed']} passed")
    lines.append("=" * 70)
    return "\n".join(lines)


def render_card_json(emission: GovernedEmission, cmss=None) -> dict:
    d = emission.to_json()
    if cmss is not None:
        d["subject"] = {
            "subject_id": cmss.subject_id, "age_years": cmss.age_years, "sex": cmss.sex,
            "mean_abs_z": cmss.mean_abs_z, "max_abs_z": cmss.max_abs_z,
            "extreme_measures": cmss.extreme_measures(),
        }
    return d
