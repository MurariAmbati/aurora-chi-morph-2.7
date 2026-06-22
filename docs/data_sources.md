# Data Sources — CHI-MORPH 2.7

All training data is **real** and **openly shared**. The acquisition layer is
fetch-or-abstain: a dataset that is absent or unverifiable is reported `POINTER` and the
corresponding arm abstains, rather than fabricating data.

## ABIDE-I FreeSurfer derivatives — REAL, auto-fetch (primary)

- **What:** per-subject FreeSurfer 5.1 `recon-all` outputs (`aseg.stats`) + a phenotypic
  table (age, sex, acquisition site, diagnosis group) for the Autism Brain Imaging Data
  Exchange I, as preprocessed and shared by the Preprocessed Connectomes Project (PCP).
- **Coverage:** 1112 subjects, age 6.5–64 y (762 < 18 y), 20 acquisition sites, both
  sexes, ASD + typically-developing controls. The default reference uses the
  **controls ≤ 22 y**.
- **Access:** public `fcp-indi` S3 bucket over plain HTTPS, no credentials.
  - Phenotypic: `…/ABIDE_Initiative/Phenotypic_V1_0b_preprocessed1.csv`
  - Stats: `…/ABIDE_Initiative/Outputs/freesurfer/5.1/<FILE_ID>/stats/aseg.stats`
- **License:** Creative Commons BY-NC-SA 3.0 (ABIDE / 1000 Functional Connectomes
  Project). Non-commercial research use, share-alike.
- **Citations:**
  - Di Martino A, et al. *The Autism Brain Imaging Data Exchange.* Mol Psychiatry 2014;19:659-667.
  - Craddock C, et al. *The Preprocessed Connectomes Project, ABIDE Preprocessed.*
  - Fischl B, et al. *Whole brain segmentation.* NeuroImage 2002 (FreeSurfer recon-all).

## ABIDE-II — POINTER

Extension cohort (additional sites / younger subjects). The derivative layout differs
from ABIDE-I; place per-subject `aseg.stats` under
`aurora-data/abide_ii/<file_id>/stats/aseg.stats` plus a phenotypic CSV
(`FILE_ID, AGE_AT_SCAN, SEX, SITE_ID`) and ingest with
`data.abide.ingest_local_stats("abide_ii", pheno_csv, stats_root)`.
License CC BY-NC-SA 3.0. Di Martino A, et al. *Sci Data* 2017;4:170010.

## NIHPD objective-2 templates — POINTER

The NIH Pediatric Database age-binned (4.5–18.5 y) nonlinear templates with tissue
priors. These are **population-average** templates — a mean developmental curve, **not**
inter-subject variance — so they cannot yield individual centiles alone; they serve as a
curve-shape prior / population anchor and are loaded by `data/nihpd.py` only if placed on
disk (access is via the project landing page / data request). Fonov V, et al.
*NeuroImage* 2011;54:313-327; Evans AC, *NeuroImage* 2006 (NIH MRI Study of Normal Brain
Development).

## IXI — POINTER

Healthy-adult cohort (~20–86 y) used only as an adult-overlap plateau sanity tail; not
pediatric. CC BY-SA 3.0; brain-development.org.

## Provenance

Every `aseg.stats` that contributes to a fitted model is recorded in the bundle with a
sha256 and byte count (`io/provenance.py`), so any result can be re-derived and audited.
