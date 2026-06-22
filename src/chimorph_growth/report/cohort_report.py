"""Cohort-level model report - what the fitted reference looks like.

Summarises a trained ``NormativeModel``: per measure, the fitted method and sample
size, the median/centile values at a few reference ages, the MixedLM scanner ICC and
sex effect, and (if present) the validation battery summary. This is the document a
methods reader needs to judge the reference before using it.
"""
from __future__ import annotations

import numpy as np

from ..measures.pf import MEASURES


def cohort_report(model, validation: dict | None = None,
                  ref_ages=(8.0, 12.0, 16.0)) -> dict:
    f = lambda x: float(np.ravel(x)[0])  # noqa: E731
    measures = []
    for m in model.measures:
        cell = model.cells.get((m, "all"))
        ref = (cell.lms or cell.curve) if cell else None
        spec = MEASURES.get(m)
        entry = {
            "measure": m,
            "label": spec.label if spec else m,
            "unit": spec.unit if spec else "",
            "method": getattr(cell.curve, "method", None) if cell and cell.curve else None,
            "lms_L": round(cell.lms.L, 3) if cell and cell.lms else None,
            "n_all": int(getattr(ref, "n", 0)) if ref else 0,
            "sex_bands": sorted(b for (mm, b) in model.cells if mm == m),
            "centiles_at_ref_age": {},
        }
        if ref is not None:
            for a in ref_ages:
                if ref.in_support(a):
                    entry["centiles_at_ref_age"][a] = {
                        c: round(f(ref.value_at_centile(a, c)), 4) for c in (3, 50, 97)
                    }
        mlm = model.mixedlm.get(m)
        if mlm:
            entry["scanner_icc"] = round(mlm.icc, 4) if mlm.icc == mlm.icc else None
            entry["site_sd"] = round(mlm.site_var ** 0.5, 4) if mlm.site_var == mlm.site_var else None
            entry["sex_effect"] = round(mlm.sex_effect, 4)
            entry["sex_effect_p"] = mlm.sex_effect_p
        measures.append(entry)

    out = {
        "tool": "chi-morph-growth", "module": "2.7",
        "cohort": model.meta.get("cohort", {}),
        "n_subjects": model.meta.get("n_subjects", 0),
        "harmonized": model.meta.get("harmonized", False),
        "measures": measures,
    }
    if validation is not None:
        out["validation"] = validation.get("summary", validation)
    return out


def render_cohort_report_text(rep: dict) -> str:
    lines = []
    lines.append("CHI-MORPH 2.7 normative reference - cohort report")
    c = rep.get("cohort", {})
    lines.append(f"  n={rep.get('n_subjects')}  sites={c.get('n_sites')}  "
                 f"age {c.get('age_min')}-{c.get('age_max')} y  harmonized={rep.get('harmonized')}")
    lines.append("  measure                method   n    scanner_ICC  sex_effect(p)")
    for m in rep["measures"]:
        icc = m.get("scanner_icc")
        se = m.get("sex_effect")
        sp = m.get("sex_effect_p")
        icc_s = f"{icc:.3f}" if icc is not None else "  -  "
        sex_s = f"{se:+.4g} (p={sp:.1g})" if se is not None else "-"
        lines.append(f"  {m['measure']:20s} {str(m.get('method')):8s} {m['n_all']:<4d} "
                     f"{icc_s:>10}  {sex_s}")
    if "validation" in rep:
        v = rep["validation"]
        lines.append(f"  validation: oracles_passed={v.get('oracles_passed')} "
                     f"calibration_pass_rate={v.get('calibration_pass_rate')} "
                     f"agreement_pass_rate={v.get('agreement_pass_rate')}")
    return "\n".join(lines)
