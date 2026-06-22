# Research-Frontier Layer — CHI-MORPH 2.7

This layer maps the tool onto the **current research literature** in two areas:
modern normative modelling, and quantitative Chiari-I posterior-fossa morphometry.
Each capability is grounded in named methods/papers and validated on the real ABIDE
cohort. RESEARCH USE ONLY — descriptive morphometry on a literature scale, not a
diagnosis.

## A. Modern normative modelling

### A1. HBR-style transfer learning to a new scanner (`transfer.py`)

The deployment problem for any normative reference is the **unseen scanner**: a new
site's raw z-scores are biased by an unknown site random effect. The field's solution
is **hierarchical Bayesian regression with transfer learning** — re-estimate only the
site-specific parameters from a small calibration sample, keeping the population fixed
effects (Kia et al., *MICCAI* 2021/2022 federated HBR; Bayer et al., *NeuroImage* 2022;
Rutherford et al., *eLife* 2023 lifespan transfer; the cortical-thickness-across-
scanners application, Bozek et al., *HBM* 2023).

We implement the same idea at the deviation level: the calibration subjects' raw
z-scores have mean `gamma` (site offset) and SD `delta` (site scale) instead of (0,1);
we estimate them with **empirical-Bayes shrinkage** toward the (0,1) prior (so a
handful of samples nudge rather than overfit) and correct new subjects by
`z_adapted = (z_raw - gamma)/delta`. `leave_site_out_transfer` validates this on the
20-site ABIDE data — holding a scanner out, adapting with ~15–20 samples, and showing
the held-out z-offset shrink toward 0 (e.g. brain-stem mean|offset| 0.28 → 0.22; an
individual badly-offset site −0.64 → −0.19).

### A2. SHASH warped likelihood (`trajectory/shash.py`)

The non-Gaussian HBR work (Fraza et al., *NeuroImage* 2021 warped BLR; de Boer et al.,
*Imaging Neuroscience* 2024, "Non-Gaussian normative modelling with HBR") models
heteroskedastic **skewness and kurtosis** with a reparameterised **sinh-arcsinh
(SHASH)** likelihood. Our SHASH arm is the same family (see `advanced_methods.md`).

### A3. Deviation-based case-control (`clinical/deviation_study.py`)

The dominant *application* of normative models is mapping **individual deviations**,
not comparing group means (Marquand et al., *Biol Psychiatry* 2016; Wolfers et al.,
*JAMA Psychiatry* 2018; Rutherford et al. 2023). We score a cohort against the
reference and report the group shift, Cohen's *d* on z, and the **extreme-deviation
burden** (infranormal z<−2 / supranormal z>+2 fractions) that captures heterogeneity a
t-test hides. Demonstrated on ABIDE: with the reference trained on controls, the autism
group shows a small but significant excess 4th-ventricle deviation (p≈0.03, d≈0.15) and
reduced crowding (p≈0.015) — exactly a normative-deviation case-control analysis on
real data.

## B. Quantitative Chiari-I posterior-fossa morphometry

Grounded in the modern CM-I morphometry literature and delivered as a panel that
computes what the input supports and **abstains (with literature priors) otherwise**.

### B1. PCF Crowdedness Index + crowded/spacious subtype (`clinical/chiari.py`)

* **Areal PCF crowdedness index** `PCF CI = hindbrain area / PCF area × 100`
  (cerebellum + brain-stem ÷ midsagittal posterior-fossa area). Published controls
  **66.2 ± 6.5 %**, CM-I **78.6 ± 6.0 %** (*Front Neurol* 2023;14:1069861, PMID
  36891476). Computed when midsagittal areas are supplied; scored against the control
  distribution.
* **Volumetric crowding** (our aseg-supported `tissue/(tissue+4V)`) is reported
  separately and explicitly distinguished from the areal index.
* **Crowded vs spacious subtype** — the two reproducible CM-I imaging subtypes carry
  prognosis (crowded → earlier surgery, more syringomyelia; Bordes/Tubbs et al., *World
  Neurosurg* 2017, PMID 27588590). We return a literature-anchored two-Gaussian
  posterior from the PCF CI (or, in fallback, the volumetric-crowding percentile).

### B2. Literature reference catalog (`clinical/literature.py`)

Published group means ± SD with citations, used as priors and cross-checks: PCF bony
volume (control 158 vs CM-I 129 ml; needs CT), tonsillar herniation (threshold > 5 mm
below McRae's line), CSF peak velocities, net flow, Vaquero syrinx index. These are
literature **constants**, clearly labelled — never fabricated subject data.

### B3. CSF foramen-magnum hydrodynamics (`clinical/csf_flow.py`)

CM-I is fundamentally a **CSF-flow disorder at the craniocervical junction**. The
modern axis is phase-contrast / 4D-flow MRI: caudal (NVmax) and cranial (PVmax) peak
velocities and net flow (controls PVmax 8.3, CM-I 9.9 cm/s; net flow 4.05 vs 1.01 ml;
*Front Neurol* 2023). FreeSurfer carries no flow data, so this arm **abstains** for
structural cohorts and scores supplied phase-contrast metrics against the literature.

### B4. Automated PCF volumetry context

Atlas-based / deep-learning PCF and tissue-content volumetry is now standard (Bagci/Lee,
*AJNR* 2013;34:1758, PMID 23681361; 2024 systematic review of posterior-fossa
volumetric segmentation, *Neurosurg Rev* doi:10.1007/s10143-024-02366-4). Our volumes
come from the same `aseg` family; the panel is built to ingest such volumetric inputs.

---

### Using it

```bash
chi-morph-growth transfer --measure brainstem_vol          # leave-site-out adaptation demo
chi-morph-growth deviation-study --group-a asd             # ASD-vs-control normative deviations
chi-morph-growth chiari --aseg s.stats --age 11 --sex M \
    --hindbrain-area 2350 --pcf-area 3100                  # CM-I panel + subtype
chi-morph-growth literature                                # the reference catalog
```

API: `POST /chiari`, `GET /subtype`, `GET /literature`. Python: `transfer.adapt_to_site`,
`transfer.leave_site_out_transfer`, `clinical.deviation_study`, `clinical.chiari_panel`.
