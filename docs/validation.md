# Validation — CHI-MORPH 2.7

How to reproduce the validation, and what "passing" means.

## Run it

```bash
pytest -m "not slow and not realdata"   # fast unit + synthetic (≈ 1 min)
pytest -m slow                          # closed-form oracles
pytest -m realdata                      # real ABIDE integration (needs the cohort)
pytest                                  # everything
chi-morph-growth validate --out derivatives/validation.json   # battery on real data
```

## Oracles (the estimators are correct in principle)

Generated from a known model; the fitter must recover it.

| oracle | target | pass criterion |
|---|---|---|
| mean recovery | logistic `mu(age)` | nRMSE < 0.06 |
| heteroscedastic SD | linear `sigma(age)` | median SD ratio ∈ (0.75, 1.3) |
| z calibration | held-out z | mean ≈ 0, SD ≈ 1, 95% coverage |
| LMS skew | Box-Cox `L = −1.5` | median nRMSE < 0.08, residual skew < 0.5 |

Typical observed: nRMSE ≈ 0.008, SD ratio ≈ 1.07, z = (0.03, 0.99), L recovered ≈ −1.3.

## Calibration (centiles are real, on real data)

Fit on a training split of the ABIDE cohort, measure empirical coverage of P3…P97 on the
held-out split. Pass: mean absolute deviation between observed and nominal coverage
< 0.06. Typical: cerebellum 0.034, brain-stem 0.013, crowding 0.051 — all pass, with
observed coverage monotone across centiles.

## Cross-validation (generalisation)

- **k-fold** out-of-fold R² of the mean curve. Low/near-zero for nearly age-invariant
  measures (cerebellum, crowding) — reported honestly; high for genuine growth
  (brain-stem ≈ 0.15).
- **leave-site-out** R² and the held-out site's z-mean/z-SD — the cross-scanner
  generalisation test.

## Method agreement (not a parametric artefact)

LMS vs quantile-regression centiles: median relative discrepancy < 0.08 and monotone.
Typical: 0.0004–0.014.

## Scanner effects

Mixed-effects ICC per measure (real ABIDE controls ≤ 22 y): brain-stem ≈ 0.20 (most
scanner-sensitive), cerebellum ≈ 0.09, 4th ventricle ≈ 0.05, eTIV-normalised fractions
≈ 0.00 (normalisation removes scanner scaling). Sex effects: volumes male > female
(p ≪ 0.001); crowding ratio shows no sex effect (p ≈ 0.9), as expected for a ratio.

## Governance

Gates, prohibited-language scanner (including a self-suppression check on the tool's own
disclaimers), and audit-chain tamper detection are all unit-tested — see the validation
matrix V12–V16.
