# Known Limitations — CHI-MORPH 2.7

These are stated plainly so the tool is not over-trusted.

## Reference cohort

- **Not a population census.** ABIDE is a multi-site *research-volunteer* sample
  (controls + ASD). Percentiles are relative to the ABIDE control distribution and may
  not transfer to other populations, ethnicities, or scanners not represented.
- **Sex** is the ABIDE binary phenotype; the model does not distinguish gender from
  recorded sex and the female sample is smaller (sex-specific cells fall back to pooled
  `all` below 40 subjects).
- **Age range.** The default reference is ≤ 22 y; the youngest ABIDE subjects are ~6.5 y.
  Below ~6 y there is little/no support — scores there are extrapolated and gated.

## Measurement

- **No bone.** FreeSurfer `aseg` does not segment bone, so osseous posterior-fossa volume
  and the skull-base angles (clivo-axial, Wackenheim, Boogard) **cannot** be computed from
  the aseg arm; it abstains. The landmark arm computes them only from a supplied 3-D
  landmark set.
- **PF volume is a contents proxy.** `pf_contents_vol` is the neural + 4th-ventricular CSF
  occupying the fossa, not the bony PF volume; named accordingly.
- **`aseg` segmentation error** propagates into the measures; no per-subject QC of the
  upstream FreeSurfer run is performed beyond requiring the needed structures to be present.

## Modelling

- **Cross-sectional → no longitudinal validation.** ABIDE has one scan per subject, so
  "expected future crowding" is a **centile-tracking projection** with an *assumed* drift
  rate, not a longitudinally-validated forecast. Supplying a longitudinal cohort lets the
  same machinery estimate drift empirically.
- **Low age-related signal for some measures.** Cerebellum volume and crowding ratio are
  nearly age-invariant past ~6 y, so cross-validated R² is near zero — by design, not a
  bug. The centiles are still calibrated; the measure is simply close to an age-
  independent reference in this band.
- **Constant-L LMS.** `L` is global, not age-varying — a deliberate simplification for
  these sample sizes. It captures the dominant skew a Gaussian z would miss but not
  age-varying skewness.
- **Site as random intercept only.** The mixed model captures additive scanner offsets,
  not scanner-by-age interactions; harmonisation is location/scale, not full
  covariate-preserving ComBat-GAM.

## Research-frontier layer

- **Transfer learning** corrects a new scanner's additive/multiplicative z-bias from a
  small calibration sample; it assumes that sample is representative of that site and
  does not fix non-affine site effects. It needs ≥ ~10–20 calibration subjects.
- **Deviation case-control** is demonstrated with ABIDE autism vs control (the only
  case group in this dataset). It is a *methods* demonstration of normative-deviation
  analysis, **not** a claim about autism or Chiari; a Chiari cohort would be ingested
  the same way.
- **Chiari panel** mixes computed measures with **literature priors**. The areal PCF
  crowdedness index, bony PF volume, tonsil descent, and CSF flow are **not** derivable
  from `aseg` and abstain unless the corresponding inputs (midsagittal areas, CT, bony
  landmarks, phase-contrast MRI) are supplied. The volumetric crowding ratio is a
  distinct measure from the areal PCF CI and is labelled as such.
- **Literature reference values** are published group means ± SD used as priors/cross-
  checks. They come from specific cohorts (largely adult CM-I case-control) and may not
  transfer to pediatric or other populations; they are not a substitute for a matched
  normative reference.
- The **crowded/spacious subtype** posterior is a literature-anchored two-class score,
  not a validated classifier with its own ROC on this data.

## Scope

- Descriptive only. An extreme percentile is a **tail position**, not a pathology label,
  severity score, or prediction. Governance blocks language that would imply otherwise.
- **Not a medical device.** See `regulatory/intended_use.md`.
