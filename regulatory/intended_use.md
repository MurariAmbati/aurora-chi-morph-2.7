# Intended Use — CHI-MORPH 2.7

## Statement of intended use

`chimorph_growth` is a **research methods tool** for building and querying **normative
growth-trajectory models** of pediatric posterior-fossa morphometry. It estimates
age- and sex-specific reference distributions (percentile curves) for a set of
volumetric measures derived from existing brain-MRI segmentations, and reports where an
individual measurement falls within that reference distribution (a percentile and
z-score), together with uncertainty.

It is intended for use by **researchers and methods developers** working with
de-identified, already-acquired imaging derivatives.

## What it is NOT

- It is **not a medical device** and has not been cleared or approved by any regulator.
- It does **not** diagnose, screen for, triage, or exclude Chiari malformation or any
  other condition.
- It does **not** provide prognosis, recommend or discourage surgery or any treatment,
  or assess decompression adequacy.
- It does **not** take any autonomous action.
- A percentile or z-score it reports is a **descriptive population statistic**, not a
  clinical threshold and not a measure of disease severity.

## Inputs

- Real, openly-shared FreeSurfer `aseg.stats` derivatives (primary: ABIDE-I via the
  Preprocessed Connectomes Project), with phenotypic age / sex / acquisition-site.
- Optionally, a user's own FreeSurfer `aseg.stats` plus a phenotypic table in the same
  layout, or a 3-D bony landmark set for the skull-base-angle arm.

## Outputs

- Fitted normative percentile curves per measure and sex band.
- Per-subject percentile + z-score ("pediatric CMSS-component" vector).
- Centile-tracking forecasts with uncertainty.
- A validation report (oracles, held-out calibration, cross-validation, agreement).

## Governance posture

Non-autonomous, research-use-only. Every reported number passes hard-stop gates and a
prohibited-language scanner, and is recorded in a hash-chained audit log. The tool
**withholds** (fails closed) rather than emit a percentile it cannot stand behind — too
few reference subjects, age outside the reference support, or missing uncertainty.

## Real-data-only invariant

No synthetic subject contributes to any reported number. Synthetic data is used **only**
in `validate/oracles.py` to test that the estimators recover known ground truth, and is
never emitted as if it described a real cohort.
