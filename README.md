<p align="center">
  <img src="docs/assets/hero.svg" alt="CHI-MORPH 2.7 — Pediatric Posterior-Fossa Normative Growth Charts" width="100%">
</p>

<h1 align="center">CHI-MORPH 2.7 · <code>chimorph_growth</code></h1>

<p align="center">
  <b>Brain growth charts for the posterior fossa.</b><br>
  Turn a raw FreeSurfer volume into an <b>age- &amp; sex-referenced percentile and z-score</b> —
  <i>"this cerebellum is the 6th percentile for a 9-year-old male"</i> — with forecasting,
  modern normative-modeling analytics, and a literature-grounded Chiari-I panel.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.7.2-2dd4bf" alt="version">
  <img src="https://img.shields.io/badge/python-3.10%2B-4c8bf5" alt="python">
  <img src="https://img.shields.io/badge/tests-82%20passing-34d399" alt="tests">
  <img src="https://img.shields.io/badge/ruff-clean-46a2f1" alt="ruff">
  <img src="https://img.shields.io/badge/data-real%20(ABIDE)-22a06b" alt="data">
  <img src="https://img.shields.io/badge/license-RUO--NONCLINICAL-f59e0b" alt="license">
  <img src="https://img.shields.io/badge/status-RESEARCH%20USE%20ONLY-ef4444" alt="status">
</p>

<p align="center">
  <a href="#6-quickstart">Quickstart</a> ·
  <a href="#3-methods">Methods</a> ·
  <a href="#7-command-line-reference">CLI</a> ·
  <a href="#11-validation">Validation</a> ·
  <a href="#15-documentation-index">Docs</a>
</p>

---

**`chimorph_growth`** learns **normative pediatric growth curves** for posterior-fossa (PF)
morphometry and scores any individual measurement against them. On top of the core
percentile engine it adds a research-grade **advanced-analytics** layer (SHASH, multivariate
Mahalanobis, growth velocity, extreme-value tails, PF-age, allometry, conformal) and a
**research-frontier** layer (HBR-style transfer learning to new scanners, normative-deviation
case-control, and a literature-grounded Chiari-I morphometric panel).

It is trained on **real, openly-shared neuroimaging derivatives** (ABIDE-I FreeSurfer
`aseg.stats`, fetched over plain HTTPS with no credentials). **No synthetic subjects
contribute to any reported number.**

> ⚠️ **RESEARCH USE ONLY — not a medical device.** Percentiles and z-scores are
> descriptive population statistics, not clinical thresholds. No diagnosis, screening,
> triage, prognosis, treatment selection, or autonomous action. No Chiari-detection or
> surgery-benefit accuracy is claimed.

- **Version** 2.7.2 · **Module** CHI-MORPH 2.7 · **Python** ≥ 3.10 · **License** RUO-NONCLINICAL
- **Status** 63 modules · ~6,150 LOC · 82 tests green · ruff clean · trained + validated end-to-end on real data

---

## 👀 See it in action

**Point it at a real FreeSurfer segmentation and it places every posterior-fossa measure on an
age/sex growth chart.** Here it flags a real ABIDE subject (`NYU_0051122`) whose cerebellum sits
far below the 3rd centile — caught on the chart *and* across the multivariate deviation:

<p align="center">
  <img src="docs/assets/centile_example.png" alt="Normative cerebellum centile chart with a real subject below the 3rd percentile" width="80%">
</p>

```console
$ chi-morph-growth score --age 11.9 --sex M --aseg NYU_0051122/stats/aseg.stats
======================================================================
CHI-MORPH 2.7  -  Pediatric posterior-fossa normative report
RESEARCH USE ONLY - not a diagnosis, not a clinical recommendation
======================================================================
Subject: NYU_0051122   age 11.9 y   male
Univariate spread: mean|z| = 2.75, max|z| = 4.32
Tail measures (|z|>2, descriptive only): cerebellum_vol, pf_tissue_vol, crowding_ratio, ...
Integrated multivariate position (Mahalanobis D=6.76): 100th percentile of the joint reference (k=4 measures)
PF-age: 6.9 y vs chronological 11.9 y  (gap -5.0 y, reliability low (CV R2=0.16))
----------------------------------------------------------------------
Cerebellum volume     = 7.213e+04 mm^3: 0th  percentile for a 11.9-year-old male (z = -3.03)
Brain-stem volume     = 2.008e+04 mm^3: 50th percentile for a 11.9-year-old male (z = -0.01)
Fourth-ventricle vol  = 2522       mm^3: 85th percentile for a 11.9-year-old male (z = +1.05)
PF crowding ratio     = 0.9734     ratio: 0th  percentile for a 11.9-year-old male (z = -3.66)
Cerebellum / eTIV     = 0.04782    ratio: 0th  percentile for a 11.9-year-old male (z = -4.32)
----------------------------------------------------------------------
RESEARCH USE ONLY. ... a descriptive population percentile and z-score ... not a diagnosis ...
No synthetic subjects contribute to the reported numbers.
audit: cdc466bb19d52e19   gates: 9/9 passed
```

> Every number is traceable: trained on **real** ABIDE FreeSurfer volumes, sha256-anchored, and
> passed through fail-closed governance (9/9 gates) before it is ever printed. The brain-stem at
> the 50th percentile while the cerebellum is at the 0th is exactly the kind of *selective*
> deviation a single tonsil measurement misses.

---

## Table of contents

1. [Why this exists](#1-why-this-exists)
2. [What it computes](#2-what-it-computes)
3. [Methods](#3-methods)
4. [Architecture](#4-architecture)
5. [Installation](#5-installation)
6. [Quickstart](#6-quickstart)
7. [Command-line reference](#7-command-line-reference)
8. [Python API](#8-python-api)
9. [HTTP API](#9-http-api)
10. [Outputs (worked examples)](#10-outputs-worked-examples)
11. [Validation](#11-validation)
12. [Data sources](#12-data-sources)
13. [Governance & reproducibility](#13-governance--reproducibility)
14. [Known limitations](#14-known-limitations)
15. [Documentation index](#15-documentation-index)
16. [References](#16-references)

---

## 1. Why this exists

In pediatrics an absolute number ("tonsils 6 mm", "small cerebellum") is hard to act on
because the brain is still growing: the same value means different things at 7 and at 17.
The decision-useful statement is **relative to age and sex** — *"this is the 95th-
percentile value for this age"*. CHI-MORPH 2.7 builds the normative reference that makes
that statement, with honest uncertainty and an explicit account of scanner effects, and
then layers on the analytics that modern normative-modeling and Chiari-morphometry
research actually use.

## 2. What it computes

Per measure, per sex band (`M`/`F` when populated, plus a pooled `all`):

| measure | definition | unit |
|---|---|---|
| `cerebellum_vol` | total cerebellar grey + white (L+R cortex + WM) — exact from `aseg` | mm³ |
| `brainstem_vol` | brain-stem segmentation volume | mm³ |
| `fourth_ventricle_vol` | 4th-ventricle CSF | mm³ |
| `pf_tissue_vol` | cerebellum + brain-stem (neural tissue) | mm³ |
| `pf_contents_vol` | cerebellum + brain-stem + 4th ventricle (the fossa *contents*) | mm³ |
| `crowding_ratio` | tissue / (tissue + 4V CSF) — the volumetric "crowded posterior fossa" | ratio |
| `cerebellum_frac` | `cerebellum_vol` ÷ eTIV (head-size-adjusted) | ratio |
| `pf_contents_frac` | `pf_contents_vol` ÷ eTIV | ratio |

**Out of scope for the `aseg` arm (handled honestly):** the *bony* posterior-fossa
boundary is not in a FreeSurfer segmentation, so a true osseous PF volume and the
**skull-base angles** (clivo-axial, Wackenheim, Boogard) cannot be computed from these
derivatives. The `measures/skullbase.py` arm computes them from a supplied 3-D landmark
set and **abstains** for `aseg`-only cohorts — it never invents bony geometry. Likewise,
the *areal* PCF crowdedness index and CSF flow abstain unless the right inputs are given
(see §3C).

## 3. Methods

### 3A. Four complementary normative engines

Each engine yields a percentile/z; reporting all of them makes disagreement visible
instead of hiding it behind a single number.

1. **Mean + heteroscedastic-SD curve** — Gaussian-process regression for the conditional
   mean `μ(age)` and a kernel-smoothed conditional **population SD** `σ(age)`
   (note: population spread, *not* the epistemic SE of the mean — conflating them is the
   classic normative bug). Falls back to a penalised polynomial when data are sparse.
2. **LMS** (Cole–Green) — the WHO/CDC growth-chart method: a smooth median `M(age)`
   (kernel-weighted median, outlier-robust), coefficient of variation `S(age)`, and a
   Box-Cox skew `L`. The **primary** percentile.
3. **SHASH** (sinh-arcsinh warped likelihood) — the PCNtoolkit / brain-charts class of
   model: a maximum-likelihood **skew + kurtosis** family that generalises LMS and, on
   real data, beats the Gaussian on every measure. Two-stage fit (reuse the curve's
   mean/SD shape, fit four shape scalars) keeps it fast.
4. **Quantile-regression centiles** — distribution-free; agreement with LMS is a
   validation metric.

Plus, **per measure**, a **mixed-effects model** — `spline(age) + sex` fixed, **site
(scanner) random intercept** — estimated by OLS + the ANOVA method-of-moments variance
component (robust where REML collapses). It reports the scanner **ICC** and the sex
effect, and an optional **ComBat** harmoniser for cross-site pooling.

### 3B. Advanced analytics (`docs/advanced_methods.md`)

- **Multivariate Mahalanobis** deviation — one calibrated χ²ₖ percentile for the *whole*
  PF configuration (Ledoit-Wolf-shrunk correlation), plus PCA co-deviation modes. The
  proper integrated CMSS.
- **Growth velocity / acceleration** — dμ/dage with bootstrap bands, peak velocity, and
  SITAR-style maturational age (tempo, not just amplitude).
- **Extreme-value (GPD) tails** — peaks-over-threshold for reliable far-out centiles and
  a tail index that detects *bounded* tails (crowding ratio ≤ 1).
- **Morphometric PF-age** — ridge age-prediction with de Lange bias correction (floored
  to keep a weak predictor stable) and a cross-validated reliability flag.
- **Allometry (SMA/RMA)** — reduced-major-axis log-log scaling vs eTIV with an exact
  isometry test (OLS is *wrong* here — it attenuates the slope), plus conditional
  centiles.
- **Conformal prediction** — distribution-free coverage guarantees + bootstrap
  reference-curve bands.
- **Distribution-family model selection** — out-of-fold log-likelihood picks gaussian /
  lms / shash per measure.

### 3C. Research-frontier layer (`docs/modern_research.md`)

Mapped onto the current literature and validated on real data:

- **HBR-style transfer learning** (`transfer.py`) — deploy the reference on a *new unseen
  scanner* by re-estimating only its site random effect (empirical-Bayes offset + scale)
  from a handful of calibration samples (Kia 2021; Bayer 2022; Fraza/de Boer 2024).
- **Deviation-based case-control** (`clinical/deviation_study.py`) — the modern
  application: individual deviations + extreme-burden, not group means (Marquand 2016;
  Wolfers 2018; Rutherford 2023).
- **Chiari-I morphometric panel** (`clinical/`) — literature-grounded **PCF Crowdedness
  Index** (controls 66% vs CM-I 79%), **crowded-vs-spacious subtyping** (prognostic),
  bony-volume / tonsil-descent / **CSF foramen-magnum hydrodynamics** arms that abstain
  with cited literature priors when CT / phase-contrast / bony landmarks are absent.

Full method write-ups with equations and citations are in `docs/methods.md`,
`docs/advanced_methods.md`, and `docs/modern_research.md`.

## 4. Architecture

```
                 fetch-or-abstain (HTTPS, sha256)
ABIDE S3  ──▶  data/fetch ──▶ aurora-data/abide_i/<id>/stats/aseg.stats + phenotypic.csv
                                   │
            data/aseg ─parse─▶ measures/pf ─▶ data/cohort.Cohort   (subjects × measures × {age,sex,site})
                                   ▼
   trajectory/  curves (GPR μ+σ) · lms (Cole) · shash (warped ML) · quantile · mixedlm (site ICC) · forecast
                                   ▼
            model/NormativeModel  ──serialize──▶  model/NormativeBundle (JSON + sha256 provenance)
            ├─ zscore/ (CMSS vector)        ├─ multivariate/ (Mahalanobis)     ├─ analysis/ (velocity, extremes,
            ├─ measures/harmonize (ComBat)  ├─ transfer.py (HBR adaptation)    │             brainage, allometry, suite)
            └─ clinical/ (Chiari panel, subtyping, CSF flow, deviation study, literature priors)
                                   ▼
            governance/ (gates + prohibited-language scanner + hash-chained audit)  ──▶ GovernedEmission
                                   ▼
            report/ (subject card, cohort report, centile figures) · cli.py · api.py · pipeline.py
```

| package | responsibility |
|---|---|
| `data/` | fetch-or-abstain acquisition, `aseg` parsing, cohort assembly, manifest, registry |
| `measures/` | PF measure derivation, crowding, skull-base (abstaining), ComBat harmonisation |
| `trajectory/` | GPR curve, LMS, SHASH, quantile centiles, mixed-effects, velocity, conformal, forecast |
| `model/` | `NormativeModel` (per measure/sex) + portable bundle + family comparison |
| `zscore/` | per-subject score + pediatric CMSS-component vector |
| `multivariate/` | Mahalanobis joint deviation + co-deviation modes |
| `analysis/` | extreme-value tails, PF-age, allometry, analytics orchestrator |
| `transfer.py` | HBR-style transfer/adaptation to a new site |
| `clinical/` | Chiari panel, crowded/spacious subtyping, CSF flow, deviation study, literature catalog |
| `validate/` | oracles, centile calibration, cross-validation, battery |
| `governance/` | prohibited scanner, hard-stop gates, audit chain, composer |
| `report/` | subject card, cohort report, centile figures |
| `cli.py` `api.py` `pipeline.py` | interfaces + orchestration |

## 5. Installation

```bash
pip install -e .            # core: numpy, scipy, scikit-learn, statsmodels
pip install -e ".[imaging]" # + nibabel, scikit-image (NIfTI / skull-base landmark inputs)
pip install -e ".[api]"     # + FastAPI + uvicorn
pip install -e ".[viz]"     # + matplotlib (centile fan charts)
pip install -e ".[all]"     # everything + dev tools (pytest, ruff)
```

The data cache defaults to `./aurora-data` (override with `CHIMORPH_DATA`); trained
artifacts default to `./derivatives` (override with `CHIMORPH_DERIVATIVES`). Both are
git-ignored and re-derivable.

## 6. Quickstart

```bash
# 1. see what data is available (fetch-or-abstain)
chi-morph-growth data-status

# 2. fetch the real ABIDE-I cohort (phenotypic + ~1000 aseg.stats, ~8 MB, ~30 s)
chi-morph-growth fetch                      # or: python scripts/fetch_abide.py

# 3. train the normative model and save a portable bundle (SHASH + multivariate + PF-age on by default)
chi-morph-growth fit --harmonize --validate

# 4. score a subject — raw value or a real FreeSurfer aseg.stats
chi-morph-growth score --age 9  --sex M --measure cerebellum_vol --value 105000
chi-morph-growth score --age 11 --sex F --aseg path/to/aseg.stats

# 5. analytics, forecasting, charts
chi-morph-growth analyze  --measure crowding_ratio
chi-morph-growth forecast --measure crowding_ratio --age 9 --sex M --value 0.985
chi-morph-growth centiles --measure cerebellum_vol --sex M --plot cerebellum.png

# 6. research-frontier
chi-morph-growth transfer        --measure brainstem_vol          # adapt to a new scanner (leave-site-out demo)
chi-morph-growth deviation-study --group-a asd                    # normative-deviation case-control
chi-morph-growth chiari --aseg path/to/aseg.stats --age 11 --sex M \
        --hindbrain-area 2350 --pcf-area 3100                     # Chiari panel + subtype
chi-morph-growth literature                                       # the reference catalog
```

A one-shot end-to-end demo: `python scripts/run_demo.py`.

## 7. Command-line reference

| command | purpose |
|---|---|
| `data-status` | fetch-or-abstain status of every registered dataset |
| `fetch` | download the real ABIDE cohort (`--max`, `--controls-only`, `--workers`) |
| `build-cohort` | assemble + summarise the subject table (`--out` CSV) |
| `fit` | train + save a bundle (`--harmonize`, `--validate`, `--no-advanced`, `--no-quantile`) |
| `score` | score a subject from raw values or a real `aseg.stats` (`--json`) |
| `analyze` | velocity, extreme tails, allometry, model selection (`--measure`, `--compare-all`) |
| `forecast` | project a measure forward with uncertainty (`--horizons`) |
| `centiles` | dump / `--plot` the centile table for a measure |
| `chiari` | Chiari morphometric panel + crowded/spacious subtype |
| `deviation-study` | normative-deviation case-control (`--group-a`, `--group-b`) |
| `transfer` | HBR-style leave-site-out adaptation to a new scanner |
| `literature` | literature reference catalog (PCF crowdedness, CSF flow, …) |
| `validate` | run the validation battery on the real cohort (`--out`) |
| `report` | cohort-level report of a trained bundle |

Run `chi-morph-growth <command> --help` for full options.

## 8. Python API

```python
from chimorph_growth.data import build_cohort
from chimorph_growth.model import fit_normative_model, build_bundle, NormativeBundle

cohort = build_cohort("abide_i", controls_only=True).filter(age_max=22)
model  = fit_normative_model(cohort, harmonize=True, advanced=True)
model.meta["n_subjects"] = len(cohort)

# per-subject percentile / z-score
score = model.score("crowding_ratio", age=9.0, sex="M", value=0.985)
print(score.statement())                       # "... Nth percentile for a 9.0-year-old male"

# the full pediatric CMSS-component vector + integrated multivariate deviation
cmss = model.cmss("subj01", 9.0, "M", subject_measures)
mh   = model.mahalanobis(cmss)                 # Mahalanobis χ²ₖ percentile + co-deviation modes
pa   = model.pf_age(subject_measures, 9.0)     # PF-age gap

# forecasting + advanced analytics + transfer
fc   = model.forecast("crowding_ratio", 9.0, "M", 0.985)
from chimorph_growth.analysis.suite import measure_analytics
ana  = measure_analytics(cohort, model, "crowding_ratio")     # velocity, tails, allometry, selection
from chimorph_growth.transfer import adapt_to_site
adapt = adapt_to_site(model, "brainstem_vol", "all", new_site_age, new_site_value)

# persist + reload (plain JSON, sha256 provenance)
build_bundle(model, cohort).save("derivatives/normative_bundle.json")
model2 = NormativeBundle.load("derivatives/normative_bundle.json").model
```

## 9. HTTP API

```bash
CHIMORPH_BUNDLE=derivatives/normative_bundle.json \
  python -c "from chimorph_growth.api import serve; serve(port=8470)"
```

| route | method | purpose |
|---|---|---|
| `/health` | GET | liveness + RUO posture |
| `/data-status` | GET | dataset manifest |
| `/measures` | GET | measure definitions |
| `/score` | POST | governed percentile/z (enriched with Mahalanobis + PF-age) |
| `/forecast` | POST | centile-tracking forecast |
| `/centiles/{measure}` | GET | centile table |
| `/multivariate` | POST | Mahalanobis integrated deviation |
| `/pf-age` | POST | PF-age + gap |
| `/extreme/{measure}` | GET | extreme-value centile |
| `/chiari` | POST | Chiari panel + subtype |
| `/subtype` | GET | crowded/spacious posterior |
| `/literature` | GET | reference catalog |
| `/report` | GET | cohort report |

Every `/score` passes through the governance composer (gates + prohibited-language
scanner + hash-chained audit) — the API cannot emit an ungoverned percentile.

## 10. Outputs (worked examples)

**Per-subject report card** (`score`):

```
======================================================================
CHI-MORPH 2.7  -  Pediatric posterior-fossa normative report
RESEARCH USE ONLY - not a diagnosis, not a clinical recommendation
======================================================================
Subject: subject   age 11.0 y   male
Univariate spread: mean|z| = 1.14, max|z| = 1.51
Integrated multivariate position (Mahalanobis D=2.73): 89th percentile of the joint reference (k=4 measures)
PF-age: 8.5 y vs chronological 11.0 y  (gap -2.5 y, reliability low (CV R2=0.14))
----------------------------------------------------------------------
Cerebellum volume = 1.42e+05 mm^3: 59th percentile for a 11.0-year-old male (z = +0.24)
      reference: P3=1.06e+05 | P50=1.38e+05 | P97=1.71e+05  [cross-check: SHASH 58, quantile 60]
Brain-stem volume = 2.33e+04 mm^3: 92nd percentile for a 11.0-year-old male (z = +1.42)
PF crowding ratio = 0.9832 ratio: 13th percentile for a 11.0-year-old male (z = -1.14)
----------------------------------------------------------------------
RESEARCH USE ONLY. ... not a diagnosis ... No synthetic subjects contribute ...
audit: 9e2df744f4566ae3   gates: 9/9 passed
```

**Crowding forecast** (`forecast`): centile-tracking projection with horizon-growing CI.
**Analytics** (`analyze`): peak growth velocity + age-at-peak, GPD tail index (bounded
tail for crowding), best distribution family. **Chiari panel** (`chiari`): areal PCF CI
with z-vs-control, crowded/spacious posterior, and abstained arms with literature priors.

## 11. Validation

Run `pytest` (all), `pytest -m "not slow and not realdata"` (fast), `pytest -m realdata`,
or `chi-morph-growth validate`. Highlights, **measured on the real ABIDE controls ≤ 22 y**:

| check | result |
|---|---|
| closed-form oracles (mean / heteroscedastic-SD / z-calibration / LMS skew) | all pass (mean nRMSE ≈ 0.008, z ≈ N(0,1)) |
| held-out centile calibration (P3…P97 coverage) | mean abs. deviation 0.013–0.051 |
| LMS vs quantile-regression centile agreement | median rel. discrepancy < 0.02, monotone |
| SHASH vs Gaussian (out-of-sample log-likelihood) | SHASH wins on every measure (largest gain on crowding) |
| scanner ICC (mixed-effects) | brain-stem ≈ 0.20, cerebellum ≈ 0.09, eTIV-fractions ≈ 0 |
| sex effect | volumes male > female (p ≪ 0.001); crowding ratio no sex effect (p ≈ 0.9) |
| conformal coverage (target 0.90) | ≈ 0.89 |
| transfer learning (leave-site-out) | held-out scanner z-offset 0.28 → 0.22 |

Full mapping of claim → check is in `regulatory/validation_matrix.md` (V1–V20).

## 12. Data sources

Fetch-or-abstain; an absent dataset is reported `POINTER`, never fabricated.

| dataset | status | role |
|---|---|---|
| **ABIDE-I** FreeSurfer (PCP, `fcp-indi` S3) | **REAL, auto-fetch** | primary trained cohort (1112 subjects, 762 < 18 y, 20 sites; CC BY-NC-SA 3.0) |
| ABIDE-II | POINTER | extension cohort (supply `aseg.stats` in the same layout) |
| NIHPD objective-2 templates | POINTER | population-mean curve-shape prior (no inter-subject variance) |
| IXI | POINTER | adult-overlap plateau sanity |

Every `aseg.stats` that contributes to a fitted model is sha256-anchored in the bundle.
Full attribution + citations: `docs/data_sources.md`, `regulatory/model_card.md`.

## 13. Governance & reproducibility

- **Fail-closed gates** (G1–G9): real reference present, RUO-labelled, uncertainty
  present, age in support, reference cell ≥ 40 subjects, no outcome/synthetic target,
  versioned, audit replayable. A score that cannot be stood behind is **withheld** with a
  recorded reason, not emitted.
- **Prohibited-language scanner** blocks diagnosis / surgery-direction / reassurance /
  false-certainty / synthetic-data claims; the tool's own RUO disclaimers are unit-tested
  against it (no self-suppression).
- **Hash-chained audit** makes every emission tamper-evident.
- **Reproducibility**: real-data-only invariant (`SYNTHETIC_DATA_ENABLED = False`),
  deterministic seeds, sha256 provenance, plain-JSON portable bundle (no pickled
  estimators). Synthetic data appears *only* in `validate/oracles.py` to test the
  fitters, never emitted as if real.

## 14. Known limitations

Stated plainly in `docs/known_limitations.md`. In brief: ABIDE is a **cross-sectional,
research-volunteer control sample** (so forecasting is centile-tracking with an assumed
drift rate, and percentiles are relative to *that* cohort); cerebellum and crowding are
nearly **age-invariant** past ~6 y (low CV R², reported not hidden); `aseg` carries no
bone (osseous PF volume, skull-base angles, areal PCF CI, and CSF flow **abstain**);
PF-age is a **low-reliability** index on this data; literature reference values are
priors from specific (largely adult CM-I) cohorts; the deviation case-control is a
**methods demonstration** (ABIDE autism), not a clinical claim.

## 15. Documentation index

| document | contents |
|---|---|
| `docs/architecture.md` | module map + design principles |
| `docs/methods.md` | core method equations (measures, curves, LMS, SHASH, mixed-effects, forecast) |
| `docs/advanced_methods.md` | Mahalanobis, velocity, extremes, PF-age, allometry, conformal, model selection |
| `docs/modern_research.md` | transfer learning, deviation case-control, Chiari panel — with citations |
| `docs/data_sources.md` | dataset attribution + fetch coordinates |
| `docs/validation.md` | how to reproduce the validation, pass criteria |
| `docs/known_limitations.md` | full caveats |
| `docs/adr/` | architecture decision records |
| `regulatory/` | intended use, model card, validation matrix |
| `CHANGELOG.md` | version history (2.7.0 → 2.7.2) |

## 16. References

Methods and applications are grounded in (non-exhaustive):

- Cole TJ, Green PJ. *Smoothing reference centile curves: the LMS method.* Stat Med 1992.
- Jones MC, Pewsey A. *Sinh-arcsinh distributions.* Biometrika 2009.
- Marquand AF, et al. *Understanding heterogeneity… normative modelling.* Biol Psychiatry 2016.
- Wolfers T, et al. *Mapping the heterogeneity of psychosis…* JAMA Psychiatry 2018.
- Fraza CJ, et al. *Warped Bayesian linear regression for normative modelling.* NeuroImage 2021.
- Kia SM, et al. *Federated/hierarchical Bayesian normative modelling.* 2021–2022.
- Bethlehem RAI, et al. *Brain charts for the human lifespan.* Nature 2022.
- Rutherford S, et al. *Charting brain growth… normative modelling.* eLife 2023.
- de Boer A, et al. *Non-Gaussian normative modelling with hierarchical Bayesian regression.* Imaging Neuroscience 2024.
- Posterior-fossa crowdedness, bony volume, CSF dynamics in CM-I. Front Neurol 2023;14:1069861 (PMID 36891476).
- Crowded vs spacious CM-I subtypes. World Neurosurg 2017 (PMID 27588590).
- Bagci AM, et al. *Automated posterior cranial fossa volumetry by MRI.* AJNR 2013;34:1758 (PMID 23681361).

Data: Di Martino A, et al. *ABIDE.* Mol Psychiatry 2014. Craddock C, et al. *Preprocessed
Connectomes Project.* Fischl B. *FreeSurfer whole-brain segmentation.* NeuroImage 2002.

---

Licensed **RUO-NONCLINICAL** (see `LICENSE`). Part of the AURORA-NEURO / CHI-MORPH series.
Percentiles are descriptive population statistics — not a diagnosis.
