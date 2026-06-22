# ADR 0001 — Real-data-only, and a method-of-moments mixed model

## Status
Accepted (2.7.0)

## Context
CHI-MORPH 2.7 is a normative reference: its outputs are percentiles and z-scores that a
researcher may compare against an individual. Two decisions shape its trustworthiness.

### 1. Real data only
A normative model is only as honest as its reference distribution. Fabricated or
"plausible" subjects would silently corrupt every percentile. The named pediatric
repository in the brief (NIHPD) is gated and provides only population-*average* templates
(no inter-subject variance), which cannot yield individual centiles.

### 2. Mixed-effects estimation
The brief asks for a mixed-effects model (`spline(age)` fixed, subject/site random). With
cross-sectional ABIDE there is one scan per subject, so the relevant random effect is
**site** (scanner). statsmodels' REML optimiser proved fragile on this data: it collapses
the small site-intercept variance to the boundary (spurious ICC = 0) and throws
singular-matrix errors on well-conditioned data with few sites.

## Decision
1. **Real-data-only invariant** (`SYNTHETIC_DATA_ENABLED = False`). The primary reference
   is the openly-fetchable ABIDE-I FreeSurfer cohort, which carries genuine inter-subject
   variance. NIHPD/ABIDE-II/IXI are fetch-or-abstain pointers. Synthetic data appears
   **only** in closed-form oracle tests and is never emitted as real.
2. **Method-of-moments mixed model.** Fit the fixed part (`cr(age)` + sex) by OLS and
   estimate the site-intercept variance by the ANOVA moment estimator on the residuals —
   exactly the one-way random-effects ICC. Deterministic, fast, and equivalent in output
   to a converged REML fit, without the optimiser fragility.

## Consequences
- True age/sex centiles with real inter-subject spread; honest population caveats.
- Robust, reproducible scanner-ICC and sex-effect readouts across all measures.
- Forecasting is explicitly centile-tracking (cross-sectional caveat), with a hook to
  estimate drift from a longitudinal cohort when one is supplied.
- The skull-base-angle arm abstains for aseg-only cohorts rather than inventing bony
  geometry FreeSurfer cannot provide.
