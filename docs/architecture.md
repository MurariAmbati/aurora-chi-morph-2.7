# Architecture — CHI-MORPH 2.7

```
                 fetch-or-abstain (HTTPS, sha256)
ABIDE S3  ──▶  data/fetch ──▶ aurora-data/abide_i/<id>/stats/aseg.stats
                                   │                 + phenotypic.csv
                                   ▼
            data/aseg  ──parse──▶  data/abide ──▶ data/cohort.Cohort
                                   (measures/pf.derive_pf_measures)
                                   │  subjects × measures × {age,sex,site}
                                   ▼
       ┌───────────────── trajectory/ ─────────────────┐
       │  curves   (GPR mean + heteroscedastic SD)      │
       │  lms      (skew-aware centiles, primary)       │   per (measure, sex)
       │  quantile (distribution-free centiles, check)  │
       │  mixedlm  (site ICC + sex effect)  per measure │
       └───────────────────────┬───────────────────────┘
                               ▼
            model/NormativeModel ──serialize──▶ model/NormativeBundle (JSON + provenance)
                               │
        ┌──────────────┬───────┴────────┬───────────────┐
        ▼              ▼                ▼               ▼
  zscore/score   trajectory/forecast  validate/      report/
  (CMSS vector)  (centile tracking)   (oracles,      (card, cohort
        │                              calibration,   report, figures)
        ▼                              CV, agreement)
  governance/composer ──gates + prohibited scanner + audit──▶ GovernedEmission
        │
        ├─▶ cli.py   (data-status, fetch, build-cohort, fit, score, forecast, validate, report, centiles)
        └─▶ api.py   (FastAPI: /score /forecast /centiles /report /data-status)
```

## Design principles

- **Fetch-or-abstain.** Real data only; absent inputs are reported, never fabricated. A
  measure with missing inputs is omitted at the measure level; a percentile that cannot
  be stood behind is withheld at the governance level.
- **Separation of mean and spread.** z-scores use the conditional *population* SD, not the
  epistemic SE of the mean curve.
- **Three independent centile estimators** so disagreement is visible (LMS primary, GPR
  Gaussian, quantile-regression cross-check).
- **Deterministic, portable artifact.** The bundle is plain JSON (dense grids, no pickled
  estimators) with sha256 provenance — reproducible and auditable.
- **Fail-closed governance** on every reported number, with a tamper-evident audit chain.
- **Lazy heavy imports.** `import chimorph_growth` is cheap; statsmodels/sklearn/FastAPI
  load only when their arm is used.

## Module map

| package | responsibility |
|---|---|
| `data/` | fetch, aseg parsing, cohort assembly, manifest, registry |
| `measures/` | PF measure derivation, crowding, skull-base (abstaining), ComBat |
| `trajectory/` | GPR curve, LMS, quantile centiles, mixed-effects, forecast |
| `model/` | NormativeModel (per measure/sex) + bundle save/load |
| `zscore/` | per-subject score + pediatric CMSS-component vector |
| `validate/` | oracles, calibration, cross-validation, battery |
| `governance/` | prohibited scanner, gates, audit chain, composer |
| `report/` | subject card, cohort report, centile figures |
| `cli.py`, `api.py`, `pipeline.py` | interfaces + orchestration |
