"""Command-line interface for chi-morph-growth (CHI-MORPH 2.7).

Subcommands:
  data-status   fetch-or-abstain status of every registered dataset
  fetch         download the real ABIDE cohort (phenotypic + aseg.stats)
  build-cohort  assemble + summarise the subject table from on-disk derivatives
  fit           train the normative model and save a portable bundle (JSON)
  score         score a subject (raw values or a real aseg.stats) against a bundle
  forecast      project a measure forward with uncertainty (centile tracking)
  validate      run the validation battery (oracles + calibration + CV + agreement)
  report        cohort-level report of a trained bundle
  centiles      dump / plot the centile table for a measure

All printed text is ASCII (Windows cp1252-safe). RESEARCH USE ONLY.
"""
from __future__ import annotations

import argparse
import json
import sys


def _p(*a):
    print(*a, flush=True)


def cmd_data_status(args) -> int:
    from .data.manifest import data_manifest
    man = data_manifest()
    s = man["summary"]
    _p(f"datasets: REAL={s['real']} POINTER={s['pointer']} TOTAL={s['total']}")
    for d in man["datasets"]:
        _p(f"  [{d['status']:7s}] {d['key']:16s} {d['n_files']:>5} files  fetchable={d['fetchable']}")
        _p(f"            {d['title']}")
        _p(f"            license: {d['license']}")
        _p(f"            {d['detail']}")
    if args.json:
        _p(json.dumps(man, indent=2))
    return 0


def cmd_fetch(args) -> int:
    from .data import abide, fetch
    _p("fetching phenotypic table ...")
    pp = fetch.fetch_pheno(args.dataset)
    _p(f"  -> {pp}")
    rows = abide.select_file_ids(args.dataset, age_max=args.age_max,
                                 max_subjects=args.max, controls_only=args.controls_only)
    ids = [r["file_id"] for r in rows]
    _p(f"fetching {len(ids)} aseg.stats (workers={args.workers}) ...")

    def prog(done, total, ok):
        _p(f"  {done}/{total} present={ok}")
    res = fetch.fetch_aseg_many(ids, key=args.dataset, workers=args.workers, progress=prog)
    _p(f"done: {sum(res.values())}/{len(ids)} present; status: {fetch.status(args.dataset).detail}")
    return 0


def cmd_build_cohort(args) -> int:
    from .data.abide import build_cohort
    co = build_cohort(args.dataset, age_min=args.age_min, age_max=args.age_max,
                      controls_only=args.controls_only, max_subjects=args.max)
    _p(json.dumps(co.summary(), indent=2))
    for n in co.notes:
        _p("note:", n)
    if args.out:
        from .io.tables import write_csv
        rows = co.to_rows()
        cols = ["subject_id", "age_years", "sex", "site", "dx_group", "source"] + co.measures_present()
        write_csv(args.out, rows, cols)
        _p(f"wrote {len(rows)} rows -> {args.out}")
    return 0


def cmd_fit(args) -> int:
    from .pipeline import TrainConfig, train
    cfg = TrainConfig(dataset=args.dataset, age_min=args.age_min, age_max=args.age_max,
                      controls_only=args.controls_only, max_subjects=args.max,
                      harmonize=args.harmonize, fit_quantile=not args.no_quantile,
                      advanced=not args.no_advanced, validate=args.validate)

    def prog(i, n, m):
        _p(f"  fit [{i}/{n}] {m}")
    _p("training normative model on real data ...")
    bundle = train(cfg, progress=prog)
    bundle.save(args.out)
    info = bundle.info
    _p(f"trained on {info['n_subjects']} subjects; measures: {', '.join(info['measures'])}")
    _p(f"sex bands fitted: {info['sex_bands_fitted']}")
    if "validation" in bundle.info:
        _p(f"validation summary: {bundle.info['validation']['summary']}")
    _p(f"saved bundle -> {args.out}")
    return 0


def _load_bundle(path: str):
    from .model.bundle import NormativeBundle
    return NormativeBundle.load(path)


def cmd_score(args) -> int:
    from .governance import AuditLog, compose_subject_emission
    from .report.card import render_card_text
    bundle = _load_bundle(args.bundle)
    model = bundle.model

    if args.aseg:
        from .data.aseg import parse_aseg_file
        from .measures.pf import derive_pf_measures
        measures = derive_pf_measures(parse_aseg_file(args.aseg))
        if not measures:
            _p("no PF measures could be derived from that aseg.stats; abstaining.")
            return 2
    else:
        if args.measure is None or args.value is None:
            _p("provide --aseg PATH, or --measure NAME --value V")
            return 2
        measures = {args.measure: args.value}

    cm = model.cmss(args.subject_id, args.age, args.sex, measures)
    em = compose_subject_emission(cm, model, provenance=bundle.provenance, audit=AuditLog())
    mh = model.mahalanobis(cm)
    pa = model.pf_age(measures, args.age)
    if args.json:
        from .report.card import render_card_json
        card = render_card_json(em, cm)
        if mh and mh.get("available"):
            card["multivariate"] = mh
        if pa:
            card["pf_age"] = pa
        _p(json.dumps(card, indent=2))
    else:
        _p(render_card_text(em, cm, multivariate=mh, pf_age=pa))
    return 0


def cmd_analyze(args) -> int:
    from .analysis.suite import cohort_analytics, subject_analytics
    from .data.abide import build_cohort
    bundle = _load_bundle(args.bundle)
    co = build_cohort(args.dataset, age_max=args.age_max, controls_only=True)
    if len(co) == 0:
        _p("no cohort on disk; fetch first. Abstaining.")
        return 2
    out = {}
    if args.measure:
        from .analysis.suite import measure_analytics
        out["measure"] = measure_analytics(co, bundle.model, args.measure,
                                           do_compare=not args.no_compare)
    else:
        out["cohort"] = cohort_analytics(co, bundle.model, do_compare=args.compare_all)
    if args.aseg:
        from .data.aseg import parse_aseg_file
        from .measures.pf import derive_pf_measures
        meas = derive_pf_measures(parse_aseg_file(args.aseg))
        out["subject"] = subject_analytics(bundle.model, args.age, args.sex, meas)
    _p(json.dumps(out, indent=2))
    if args.out:
        from .io.tables import write_json
        write_json(args.out, out)
        _p(f"wrote -> {args.out}")
    return 0


def cmd_chiari(args) -> int:
    from .clinical.chiari import chiari_panel
    from .data.aseg import parse_aseg_file
    from .measures.pf import derive_pf_measures
    bundle = _load_bundle(args.bundle)
    measures = derive_pf_measures(parse_aseg_file(args.aseg)) if args.aseg else {}
    if not measures:
        _p("provide --aseg PATH (a real FreeSurfer aseg.stats)"); return 2
    areas = None
    if args.hindbrain_area and args.pcf_area:
        areas = {"hindbrain_area": args.hindbrain_area, "pcf_area": args.pcf_area}
    panel = chiari_panel(bundle.model, args.age, args.sex, measures, areas=areas)
    _p(json.dumps(panel.to_json(), indent=2))
    return 0


def cmd_deviation_study(args) -> int:
    from .clinical.deviation_study import deviation_study_all
    from .data.abide import build_cohort
    bundle = _load_bundle(args.bundle)
    full = build_cohort(args.dataset, age_max=args.age_max)   # controls + cases
    if len(full) == 0:
        _p("no cohort on disk; fetch first."); return 2
    rep = deviation_study_all(bundle.model, full, group_a=args.group_a, group_b=args.group_b)
    _p(json.dumps(rep, indent=2))
    if args.out:
        from .io.tables import write_json
        write_json(args.out, rep); _p(f"wrote -> {args.out}")
    return 0


def cmd_transfer(args) -> int:
    from .data.abide import build_cohort
    from .model.normative import fit_normative_model
    from .transfer import leave_site_out_transfer
    co = build_cohort(args.dataset, age_max=args.age_max, controls_only=True)
    if len(co) == 0:
        _p("no cohort on disk; fetch first."); return 2
    def fit_fn(c):
        return fit_normative_model(c, fit_quantile=False, fit_shash_model=False)
    rep = leave_site_out_transfer(fit_fn, co, args.measure, k_calib=args.k_calib)
    _p(json.dumps(rep, indent=2))
    return 0


def cmd_literature(args) -> int:
    from .clinical.literature import literature_catalog
    _p(json.dumps(literature_catalog(), indent=2))
    return 0


def cmd_forecast(args) -> int:
    bundle = _load_bundle(args.bundle)
    fc = bundle.model.forecast(args.measure, args.age, args.sex, args.value,
                               horizons=tuple(args.horizons))
    if fc is None:
        _p("no reference for that measure; abstaining.")
        return 2
    _p(json.dumps(fc.to_json(), indent=2))
    return 0


def cmd_validate(args) -> int:
    from .data.abide import build_cohort
    from .validate.battery import run_battery
    co = build_cohort(args.dataset, age_max=args.age_max, controls_only=args.controls_only)
    if len(co) == 0:
        _p("no data on disk; fetch first. Abstaining.")
        return 2
    rep = run_battery(co, measures=args.measures)
    _p(json.dumps(rep["summary"], indent=2))
    if args.out:
        from .io.tables import write_json
        write_json(args.out, rep)
        _p(f"wrote full report -> {args.out}")
    return 0


def cmd_report(args) -> int:
    from .report.cohort_report import cohort_report, render_cohort_report_text
    bundle = _load_bundle(args.bundle)
    rep = cohort_report(bundle.model, validation=bundle.info.get("validation"))
    if args.json:
        _p(json.dumps(rep, indent=2))
    else:
        _p(render_cohort_report_text(rep))
    return 0


def cmd_centiles(args) -> int:
    bundle = _load_bundle(args.bundle)
    table = bundle.model.centile_table(args.measure, args.sex)
    if table is None:
        _p("no reference for that measure/sex; abstaining.")
        return 2
    if args.plot:
        from .report.figures import plot_centile_fan
        out = plot_centile_fan(bundle.model, args.measure, args.sex, out_path=args.plot)
        _p(f"figure -> {out}" if out else "matplotlib unavailable; no figure.")
    _p(json.dumps(table, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="chi-morph-growth",
                                 description="Pediatric posterior-fossa normative growth trajectories (RESEARCH USE ONLY).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("data-status"); p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_data_status)

    p = sub.add_parser("fetch")
    p.add_argument("--dataset", default="abide_i"); p.add_argument("--max", type=int)
    p.add_argument("--age-max", type=float, dest="age_max")
    p.add_argument("--controls-only", action="store_true"); p.add_argument("--workers", type=int, default=10)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("build-cohort")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-min", type=float, dest="age_min")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--controls-only", action="store_true"); p.add_argument("--max", type=int)
    p.add_argument("--out")
    p.set_defaults(func=cmd_build_cohort)

    p = sub.add_parser("fit")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-min", type=float, dest="age_min")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--controls-only", action="store_true", default=True)
    p.add_argument("--max", type=int)
    p.add_argument("--harmonize", action="store_true")
    p.add_argument("--no-quantile", action="store_true")
    p.add_argument("--no-advanced", action="store_true",
                   help="skip SHASH / multivariate / PF-age (faster, smaller bundle)")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--out", default="derivatives/normative_bundle.json")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("analyze", help="advanced analytics: velocity, extremes, allometry, model selection, multivariate")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--measure", help="analyse one measure (else whole cohort)")
    p.add_argument("--no-compare", action="store_true", help="skip model-family selection (single measure)")
    p.add_argument("--compare-all", action="store_true", help="run model-family selection for every measure (slow)")
    p.add_argument("--aseg", help="also run subject analytics on a real aseg.stats")
    p.add_argument("--age", type=float, default=10.0)
    p.add_argument("--sex", default="all", choices=["M", "F", "all"])
    p.add_argument("--out")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("score")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--subject-id", default="subject", dest="subject_id")
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--sex", default="all", choices=["M", "F", "all"])
    p.add_argument("--aseg", help="path to a real FreeSurfer aseg.stats (scores all measures)")
    p.add_argument("--measure"); p.add_argument("--value", type=float)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("forecast")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--measure", required=True)
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--sex", default="all", choices=["M", "F", "all"])
    p.add_argument("--value", type=float, required=True)
    p.add_argument("--horizons", type=float, nargs="+", default=[1, 2, 3, 5])
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("chiari", help="Chiari morphometric panel + crowded/spacious subtype (literature-grounded)")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--aseg", required=True)
    p.add_argument("--age", type=float, required=True)
    p.add_argument("--sex", default="all", choices=["M", "F", "all"])
    p.add_argument("--hindbrain-area", type=float, dest="hindbrain_area",
                   help="midsagittal hindbrain area mm^2 (enables areal PCF crowdedness index)")
    p.add_argument("--pcf-area", type=float, dest="pcf_area", help="midsagittal PCF area mm^2")
    p.set_defaults(func=cmd_chiari)

    p = sub.add_parser("deviation-study", help="normative-deviation case-control (e.g. ASD vs control)")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--group-a", default="asd", dest="group_a")
    p.add_argument("--group-b", default="control", dest="group_b")
    p.add_argument("--out")
    p.set_defaults(func=cmd_deviation_study)

    p = sub.add_parser("transfer", help="HBR-style transfer learning: leave-site-out adaptation to a new scanner")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--measure", default="brainstem_vol")
    p.add_argument("--k-calib", type=int, default=20, dest="k_calib")
    p.set_defaults(func=cmd_transfer)

    p = sub.add_parser("literature", help="literature reference catalog (PCF crowdedness, CSF flow, ...)")
    p.set_defaults(func=cmd_literature)

    p = sub.add_parser("validate")
    p.add_argument("--dataset", default="abide_i")
    p.add_argument("--age-max", type=float, dest="age_max", default=22.0)
    p.add_argument("--controls-only", action="store_true", default=True)
    p.add_argument("--measures", nargs="+")
    p.add_argument("--out")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("report")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("centiles")
    p.add_argument("--bundle", default="derivatives/normative_bundle.json")
    p.add_argument("--measure", required=True)
    p.add_argument("--sex", default="all", choices=["M", "F", "all"])
    p.add_argument("--plot", help="write a PNG fan chart to this path")
    p.set_defaults(func=cmd_centiles)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
