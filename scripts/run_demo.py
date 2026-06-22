"""End-to-end demo on real data: fit, score a real subject, forecast, validate-lite.

Usage:
    python scripts/run_demo.py

Shows the headline capability: turn a raw posterior-fossa measurement into an
age/sex percentile and z-score, with a governed report card and a crowding forecast.
RESEARCH USE ONLY.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chimorph_growth.data.abide import build_cohort  # noqa: E402
from chimorph_growth.governance import AuditLog, compose_subject_emission  # noqa: E402
from chimorph_growth.model.normative import fit_normative_model  # noqa: E402
from chimorph_growth.report.card import render_card_text  # noqa: E402


def main() -> int:
    co = build_cohort("abide_i", controls_only=True).filter(age_max=22)
    if len(co) == 0:
        print("no data on disk; run scripts/fetch_abide.py first (the tool abstains).")
        return 2
    print(f"reference cohort: {len(co)} real subjects, {co.summary()['n_sites']} sites, "
          f"age {co.summary()['age_min']:.1f}-{co.summary()['age_max']:.1f} y")
    model = fit_normative_model(co, fit_quantile=False, advanced=True)
    model.meta["n_subjects"] = len(co)

    subj = co.subjects[len(co) // 3]
    cm = model.cmss(subj.subject_id, subj.age_years, subj.sex, subj.measures)
    em = compose_subject_emission(cm, model, provenance={"n_present": len(co)}, audit=AuditLog())
    mh = model.mahalanobis(cm)
    pa = model.pf_age(subj.measures, subj.age_years)
    print()
    print(render_card_text(em, cm, multivariate=mh, pf_age=pa))

    fc = model.forecast("crowding_ratio", subj.age_years, subj.sex,
                        subj.measures["crowding_ratio"])
    if fc:
        print("\nExpected future PF crowding ratio (centile-tracking projection):")
        for p in fc.points:
            flag = " [extrapolated]" if p.extrapolated else ""
            print(f"  age {p.age_years:4.1f} y -> {p.expected:.4f}  "
                  f"[{p.lo:.4f}, {p.hi:.4f}]{flag}")

    # advanced analytics for one measure
    from chimorph_growth.analysis.suite import measure_analytics
    print("\nAdvanced analytics - crowding_ratio:")
    ma = measure_analytics(co, model, "crowding_ratio", velocity_boot=60, do_compare=True)
    if ma.get("extreme_value"):
        ev = ma["extreme_value"]
        print(f"  extreme-value tail index (upper) = {ev['tail_index']['upper_xi']:.3f} "
              f"(<0 => bounded tail); GPD P99 = {ev['p99_gpd']:.4f} vs model {ev['p99_model']:.4f}")
    if ma.get("model_selection"):
        ms = ma["model_selection"]
        print(f"  best distribution family (out-of-sample log-lik) = {ms['selected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
