# Methods — CHI-MORPH 2.7

## 1. Measures from FreeSurfer `aseg`

Each subject's `aseg.stats` gives structure volumes (mm³) and the intracranial volume
(`ICV`/`eTIV`). We derive:

- `cerebellum_vol` = Σ(L/R cerebellar cortex + WM)
- `brainstem_vol` = Brain-Stem
- `fourth_ventricle_vol` = 4th-Ventricle
- `pf_tissue_vol` = cerebellum + brain-stem
- `pf_contents_vol` = tissue + 4th ventricle
- `crowding_ratio` = tissue / (tissue + 4th ventricle) ∈ (0, 1]
- `*_frac` = the above ÷ eTIV (head-size-adjusted)

A measure whose inputs are missing is **omitted** (abstain), never imputed. Bony PF
volume and skull-base angles are **out of scope** for `aseg` (no bone) and are handled by
a separate, abstaining landmark arm.

## 2. Mean + conditional-variance curve

For z-scores we need two smooth functions of age: the conditional mean `mu(age)` and the
conditional **population** SD `sigma(age)` (the spread of subjects, *not* the epistemic
uncertainty of the mean — conflating them is the classic normative bug).

- `mu(age)`: Gaussian-process regression (ConstantKernel × RBF + WhiteKernel) in
  normalised output space, regularised toward smooth/flat fits (RBF length-scale lower
  bound `span/8`, substantial white-noise floor) so it does not chase noise where age
  carries little signal. Falls back to a penalised polynomial below 25 points. GP
  training is thinned to ≤400 age-spread points (GP is O(n³); the mean needs no more).
- `sigma(age)`: kernel-weighted RMS of the residuals over age (heteroscedastic), floored
  at 2% of |mu|.
- `z = (y − mu)/sigma`; percentile = Φ(z).

## 3. LMS centiles (primary)

Cole-Green LMS summarises the age-conditional distribution by `M(age)` (median),
`S(age)` (relative spread) and `L` (Box-Cox power for skewness):

```
C(age, z) = M (1 + L S z)^(1/L)          z = ((y/M)^L − 1)/(L S)     (L ≠ 0)
C(age, z) = M exp(S z)                    z = ln(y/M)/S               (L = 0)
```

`M`, `S` vary smoothly with age; `L` is a single global value chosen to minimise the
residual skewness of `z`, with a **parsimony tie-break** toward `L = 1` among near-optimal
values (so symmetric measures are not pinned to a grid boundary). Constant-L is a
deliberate, documented simplification for these sample sizes.

## 4. Quantile-regression centiles (cross-check)

Conditional quantile curves `Q_q(age)` by Koenker quantile regression on a natural cubic
spline basis, with monotone rearrangement to prevent crossing. Distribution-free;
agreement with LMS is a validation metric (V6).

## 5. Mixed-effects scanner model

`y ~ cr(age) + sex` fixed, `site` random intercept. The fixed part is OLS; the random
site variance is the **ANOVA method-of-moments** estimator on the residuals — exactly the
one-way random-effects ICC. We use OLS+ANOVA rather than REML because statsmodels' REML
lbfgs is fragile here (collapses the small site variance to a spurious ICC = 0 and can
throw singular-matrix errors with few sites); the moment route is deterministic and gives
the same site-adjusted curve, ICC and sex effect.

## 6. Harmonisation (optional)

ComBat-style location/scale adjustment with light empirical-Bayes shrinkage: regress out
the biological design (age, sex), estimate per-site location/scale on the standardised
residuals, remove them, map back. Off by default (a raw reference is most transparent);
learned site parameters are stored so a new subject from a known site can be projected.

## 7. Forecasting

Centile-tracking: the expected future value at age `a'` is the normative value at the
subject's *current* percentile. Uncertainty = population band at `a'` ⊕ a `sqrt(horizon)`
tracking volatility (random-walk-in-z). With a cross-sectional reference the drift rate is
an **assumption**; with a longitudinal cohort it is estimated. Forecasts beyond the
reference support are flagged `extrapolated`.

## 8. Governance

Hard-stop gates (real reference present, RUO-labelled, uncertainty present, age in
support, cell ≥ 40, no outcome/synthetic target, versioned, audit replayable) +
prohibited-language scanner + hash-chained audit. Fail-closed: a score that cannot be
stood behind is withheld with a recorded reason.
