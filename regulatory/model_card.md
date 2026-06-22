# Model Card — CHI-MORPH 2.7 Normative PF Growth Model

## Overview

A normative (reference) model of pediatric posterior-fossa morphometry. For each
measure and sex band it estimates the conditional distribution as a function of age and
reports an individual's percentile / z-score within it. Three estimators (GPR mean+SD,
LMS centiles, quantile-regression centiles) plus a mixed-effects scanner-effect model.

- **Version:** 2.7.0
- **Posture:** RUO, non-autonomous (`version.py`)
- **Task:** descriptive normative modelling (no outcome/diagnosis target)

## Training data

| dataset | provider / license | use |
|---|---|---|
| **ABIDE-I FreeSurfer derivatives** | Preprocessed Connectomes Project / ABIDE; CC BY-NC-SA 3.0 | primary reference cohort |

- **N (default reference):** the typically-developing **controls**, ages ≤ 22 y
  (~430 subjects across ~20 acquisition sites), both sexes.
- **Features:** per-subject cerebellar / brain-stem / 4th-ventricle / CSF volumes and
  eTIV, read directly from each subject's real `aseg.stats`; age, sex and acquisition
  site from the phenotypic table.
- **Provenance:** every `aseg.stats` used is sha256-anchored in the bundle.

> Citations: Di Martino et al., *Mol Psychiatry* 2014 (ABIDE); Craddock et al., the
> Preprocessed Connectomes Project (derivatives); Fischl, *NeuroImage* 2002 (FreeSurfer
> recon-all). See `docs/data_sources.md`.

## Intended users / use

Researchers and methods developers; de-identified data only. See `intended_use.md`.

## Metrics (real-data, held-out)

- **Centile calibration** — held-out empirical coverage of P3…P97 vs nominal; mean
  absolute deviation typically < 0.05.
- **Method agreement** — LMS vs quantile-regression centiles; median relative
  discrepancy typically < 0.02, monotone.
- **Cross-validation** — k-fold and leave-site-out predictive R² (low for nearly
  age-invariant measures, by design) and cross-scanner z-calibration.
- **Mixed-effects scanner ICC** — e.g. brain-stem ≈ 0.20, cerebellum ≈ 0.09,
  eTIV-normalised fractions ≈ 0 (normalisation removes scanner scaling).
- **Oracles** — closed-form recovery of mean, heteroscedastic SD, z-calibration, and
  LMS skew, all passing.

## Ethical considerations / limitations

- ABIDE is a **research-volunteer control sample**, not a population census; percentiles
  are relative to that cohort and may not transfer to other populations.
- **Cross-sectional**: forecasts are centile-tracking projections with an assumed drift
  rate, not longitudinally validated.
- Sex is recorded as the ABIDE binary phenotype; the model does not address intersex or
  gender as distinct from recorded sex.
- The model is **descriptive**; an extreme percentile is a tail position, **not** a
  pathology label. Governance blocks language that would imply otherwise.

## Caveats & recommendations

Use the validation report to judge a measure before relying on its percentiles. Prefer
eTIV-normalised fractions when comparing across head sizes. Supply a longitudinal cohort
to obtain empirically-validated forecasts. Do not use for any clinical decision.
