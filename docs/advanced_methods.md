# Advanced Analytics — CHI-MORPH 2.7

Beyond the standard percentile curves, 2.7 ships a research-grade analytics layer. Each
method below is fit/validated on the real ABIDE cohort and exposed through the
`analyze` CLI command, the API, and the Python API.

## 1. SHASH warped distributional model (skew + kurtosis)

The modern normative-modelling workhorse (PCNtoolkit / Bethlehem brain-charts class),
generalising LMS. The age-conditional distribution is a four-parameter **sinh-arcsinh**
family fit by **maximum likelihood**; the standardised deviate is

    z = sinh( delta * asinh((y - mu(age))/sigma(age)) - epsilon )   ~ N(0,1)

with `epsilon` = skew and `delta` = tail weight (kurtosis). It reduces to a Gaussian at
`epsilon=0, delta=1`, so it never fits worse; the extra parameters only help where the
data are genuinely non-Gaussian. **Two-stage fit:** the robust GPR mean/SD shape is
taken from the curve arm, then four scalars (location/scale correction + skew +
log-kurtosis) are fit by ML — fast enough to run for every measure and sex band.

*On real data:* SHASH beats the Gaussian on every PF measure by out-of-sample
log-likelihood, with the largest gain on the strongly left-skewed, ceiling-bounded
**crowding ratio**. It is the `percentile_shash` cross-check in every score.

## 2. Multivariate normative model — Mahalanobis deviation

The per-measure z-scores are correlated; averaging |z| double-counts redundancy. The
**Mahalanobis distance** `D^2 = z^T R^-1 z` (with `R` the reference correlation,
Ledoit-Wolf-shrunk to stay invertible) gives one **calibrated multivariate percentile**
(`D^2 ~ chi^2_k`) for "how unusual is this whole posterior-fossa configuration". Scoring
uses the sub-correlation for whatever measures are present, and a **PCA of the reference
z-vectors** yields the dominant co-deviation modes (e.g. "global PF size" vs
"crowding-specific"). This is the proper integrated CMSS.

## 3. Growth velocity / acceleration (tempo)

Differentiating the trajectory answers "is it growing at the right **rate**":
`velocity(age) = d mu/d age`, `acceleration = d^2 mu/d age^2`, with a **bootstrap
confidence band**, the **peak growth velocity** and the **age at peak velocity**. For an
individual, a SITAR-style **maturational age** (invert the median curve) describes
developmental tempo independently of absolute size.

## 4. Extreme-value tails (GPD / peaks-over-threshold)

The tails are where percentiles matter most and are least reliable. A **generalized
Pareto** fit to the z-score exceedances over a high threshold gives principled extreme
quantiles and a **tail index** `xi`: `xi < 0` = **bounded** tail (a finite maximum —
correctly detected for crowding ratio, which cannot exceed 1), `xi > 0` = heavy. The
GPD extreme centiles are compared to the model extrapolation.

## 5. Morphometric PF-age

A ridge regression predicts age from the PF feature vector; the **PF-age gap**
(predicted − chronological) is a maturation index. The de Lange bias correction is
applied with a **floored slope** (so a weak predictor cannot explode the correction) and
the result is clamped and tagged with a **reliability** flag from the cross-validated
R². On ABIDE PF-age is a *low-reliability* index (PF volumes weakly predict age past
~6 y) — reported honestly, not oversold.

## 6. Allometry (SMA) + conditional centiles

Log-log scaling of a structure against eTIV by **standardised (reduced) major axis**
regression — the correct allometric estimator, since OLS attenuates the slope when both
variables have error. Reports the **allometric exponent** with CI, an **isometry test**
(exact major-axis test vs `b=1`), and flags low-`r^2` relationships as "no scaling".
**Conditional centiles** give the percentile of one measure *given* a covariate (e.g.
crowding given head size) by partialling the covariate out.

## 7. Conformal prediction + bootstrap reference bands

**Split-conformal** turns the normative z into a finite-sample, distribution-free
prediction interval with guaranteed `1-alpha` coverage (validated on a held-out split,
~0.89 at target 0.90). **Bootstrap bands** quantify the epistemic uncertainty of the
centile curves themselves.

## 8. Distribution-family model selection

Per measure, `gaussian` / `lms` / `shash` are compared by **out-of-fold mean
log-likelihood** (a strictly proper score); the best family is selected. This justifies
SHASH where the data need it and the simpler model otherwise.

---

### Using it

```bash
chi-morph-growth fit                              # advanced=on by default (SHASH + multivariate + PF-age)
chi-morph-growth analyze --measure crowding_ratio # velocity, extreme tail, allometry, model selection
chi-morph-growth analyze                          # whole-cohort analytics
chi-morph-growth score --age 9 --sex M --aseg s.stats   # card now includes Mahalanobis + PF-age + SHASH
```

API: `POST /multivariate`, `POST /pf-age`, `GET /extreme/{measure}`, and an enriched
`POST /score`. Python: `model.mahalanobis(cmss)`, `model.pf_age(...)`,
`analysis.suite.measure_analytics(...)`, `trajectory.shash.fit_shash(...)`.
