# Changelog — CHI-MORPH 2.7 (`chimorph_growth`)

All notable changes to this module. Dates are ISO. RESEARCH USE ONLY.

## [2.7.2] — 2026-06-22 — Research-frontier layer

Mapped the tool onto the current research literature (normative modelling + Chiari-I
morphometry), grounded in cited papers and validated on real ABIDE data.

### Added
- **HBR-style transfer learning** (`transfer.py`): adapt the reference to a new, unseen
  scanner by re-estimating its site random effect (empirical-Bayes offset + scale) from a
  small calibration sample; `leave_site_out_transfer` validates on the 20-site cohort.
- **Deviation-based case-control** (`clinical/deviation_study.py`): individual-deviation
  group analysis with extreme-burden (infranormal/supranormal tails) and Cohen's *d*.
- **Chiari-I morphometric panel** (`clinical/chiari.py`): areal **PCF Crowdedness Index**,
  **crowded-vs-spacious subtyping**, and a panel that computes aseg-supported metrics and
  **abstains with literature priors** on the rest (bony volume, tonsil descent, CSF flow).
- **CSF foramen-magnum hydrodynamics** (`clinical/csf_flow.py`): abstains for structural
  cohorts; scores supplied phase-contrast metrics against literature.
- **Literature reference catalog** (`clinical/literature.py`): cited published values
  (PCF crowdedness, bony volume, tonsil descent, CSF velocity/flow, Vaquero index).
- CLI: `transfer`, `deviation-study`, `chiari`, `literature`. API: `/chiari`, `/subtype`,
  `/literature`. New `docs/modern_research.md`.

### Fixed
- **eTIV-fraction miscalibration** (surfaced by the deviation study): one subject's corrupt
  FreeSurfer ICV (~9000 mm³ → `cerebellum_frac` ≈ 14) inflated the LMS median, so training
  controls scored z ≈ −1.2 on the fraction measures. Fixed two ways: an **eTIV plausibility
  guard** (0.7–2.5 L) in `derive_pf_measures`, and making **LMS `M` a kernel-weighted
  median** (Cole's definition, outlier-robust). All measures now centre at z ≈ 0.

## [2.7.1] — 2026-06-22 — Advanced analytics layer

### Added
- **SHASH** sinh-arcsinh warped distributional model (ML skew + kurtosis; two-stage fit) —
  a fourth normative engine; the `percentile_shash` cross-check in every score.
- **Multivariate Mahalanobis** deviation (χ²ₖ, Ledoit-Wolf-shrunk) + PCA co-deviation modes.
- **Growth velocity / acceleration** with bootstrap bands, peak velocity, SITAR maturational age.
- **Extreme-value GPD tails** with tail index (detects bounded tails).
- **Morphometric PF-age** (bias-corrected, reliability-flagged).
- **Allometry (SMA/RMA)** + isometry test + conditional centiles.
- **Conformal** prediction intervals + bootstrap reference bands.
- **Distribution-family model selection** by out-of-fold log-likelihood.
- CLI `analyze`; API `/multivariate`, `/pf-age`, `/extreme/{measure}`; `docs/advanced_methods.md`.

### Changed
- Mixed-effects: replaced the fragile statsmodels REML fit with OLS + ANOVA method-of-moments
  variance components (deterministic; avoids spurious ICC = 0 / singular-matrix errors).
- GPR kernel reparameterised in normalised output space + regularised toward smooth fits
  (fixes negative held-out R² on near-flat measures).

## [2.7.0] — 2026-06-22 — Initial build

- Normative pediatric posterior-fossa growth-trajectory model trained on **real** ABIDE-I
  FreeSurfer `aseg.stats` (fetch-or-abstain, no credentials, sha256 provenance).
- 8 PF measures; three centile engines (GPR / LMS / quantile); mixed-effects scanner ICC;
  ComBat harmonisation; centile-tracking forecasting.
- Validation battery (oracles, held-out calibration, cross-validation, method agreement).
- Fail-closed governance (gates + prohibited-language scanner + hash-chained audit).
- CLI + FastAPI + portable JSON bundle; full regulatory + methods documentation.
