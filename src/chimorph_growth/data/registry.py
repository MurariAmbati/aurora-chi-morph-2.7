"""Registry of the real datasets, with provider, license and fetch coordinates.

The primary trained source is **ABIDE-I** as preprocessed and openly shared by the
Preprocessed Connectomes Project (PCP): a phenotypic table (age / sex / site /
diagnosis) plus per-subject FreeSurfer ``aseg.stats`` derivatives, both fetchable
over plain HTTPS from the public ``fcp-indi`` S3 bucket with no credentials. The
posterior-fossa volumes (cerebellum, brain-stem, fourth ventricle, CSF) and eTIV
are read straight from those real derivatives, giving genuine inter-subject
variance -- the prerequisite for real age/sex centiles.

Other repositories are wired as fetch-or-abstain **pointers**:

* ``nihpd_templates`` - the NIH Pediatric Database objective-2 nonlinear
  templates. These are *population-average* templates (a mean curve, not
  inter-subject variance) and access has moved behind a request/landing page, so
  they are a pointer: if a user places the NIfTI templates on disk the loader in
  ``nihpd.py`` reads them; otherwise the arm abstains.
* ``abide_ii`` - the ABIDE-II extension (additional sites / younger subjects). Its
  derivative layout differs from ABIDE-I; wired as a pointer for the user to
  supply ``aseg.stats`` in the same on-disk layout.
* ``ixi`` - the IXI healthy-adult cohort, used only as an adult-overlap tail for
  trajectory sanity (not pediatric); pointer.

Nothing here is synthetic. A dataset that is absent or fails verification makes
the corresponding arm abstain rather than fabricate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .. import config

# Public PCP S3 (anonymous HTTPS). FILE_ID-keyed FreeSurfer 5.1 outputs.
ABIDE_I_S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
ABIDE_I_PHENO = f"{ABIDE_I_S3}/Phenotypic_V1_0b_preprocessed1.csv"
ABIDE_I_ASEG = ABIDE_I_S3 + "/Outputs/freesurfer/5.1/{file_id}/stats/aseg.stats"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    provider: str
    license: str
    citation: str
    subdir: str
    kind: str                       # "abide_pcp" | "local_templates" | "local_stats"
    fetchable: bool = False
    pheno_url: str = ""
    stats_url_template: str = ""
    notes: str = ""
    anchors: dict[str, str] = field(default_factory=dict)   # rel_path -> sha256 (filled at ingest)

    def dir(self):
        return config.data_dir(self.subdir)


DATASETS: dict[str, DatasetSpec] = {
    "abide_i": DatasetSpec(
        key="abide_i",
        title="ABIDE-I FreeSurfer derivatives (Preprocessed Connectomes Project)",
        provider="Preprocessed Connectomes Project / ABIDE / fcp-indi (AWS Open Data)",
        license="Creative Commons BY-NC-SA 3.0 (ABIDE / 1000 Functional Connectomes)",
        citation=(
            "Di Martino A, et al. The Autism Brain Imaging Data Exchange: towards "
            "large-scale evaluation of the intrinsic brain architecture in autism. "
            "Mol Psychiatry 2014;19:659-667. Derivatives: Craddock C, et al. The "
            "Preprocessed Connectomes Project, ABIDE Preprocessed. FreeSurfer 5.1 "
            "recon-all (Fischl 2002, NeuroImage)."
        ),
        subdir=config.ABIDE_I_DIR,
        kind="abide_pcp",
        fetchable=True,
        pheno_url=ABIDE_I_PHENO,
        stats_url_template=ABIDE_I_ASEG,
        notes=("1112 subjects, age 6.5-64 y (762 < 18 y), 20 acquisition sites, "
               "both sexes, ASD + typically-developing controls. Per-subject "
               "aseg.stats carry cerebellum / brain-stem / 4th-ventricle / CSF / eTIV."),
    ),
    "abide_ii": DatasetSpec(
        key="abide_ii",
        title="ABIDE-II FreeSurfer derivatives (extension cohort)",
        provider="ABIDE-II / fcp-indi (AWS Open Data)",
        license="Creative Commons BY-NC-SA 3.0",
        citation=("Di Martino A, et al. Enhancing studies of the connectome in "
                  "autism using the Autism Brain Imaging Data Exchange II. Sci Data "
                  "2017;4:170010."),
        subdir=config.ABIDE_II_DIR,
        kind="local_stats",
        fetchable=False,
        notes=("Extends the age range downward. Derivative layout differs from "
               "ABIDE-I; place per-subject aseg.stats under "
               "aurora-data/abide_ii/<file_id>/stats/aseg.stats plus a phenotypic "
               "CSV (columns FILE_ID, AGE_AT_SCAN, SEX, SITE_ID) to ingest."),
    ),
    "nihpd_templates": DatasetSpec(
        key="nihpd_templates",
        title="NIH Pediatric Database (NIHPD) objective-2 nonlinear templates",
        provider="MNI / McConnell Brain Imaging Centre (NIH MRI Study of Normal "
                 "Brain Development)",
        license="NIHPD data-use terms (research; landing-page request)",
        citation=("Fonov V, et al. Unbiased average age-appropriate atlases for "
                  "pediatric studies. NeuroImage 2011;54:313-327. NIH MRI Study of "
                  "Normal Brain Development (Evans 2006, NeuroImage)."),
        subdir=config.NIHPD_DIR,
        kind="local_templates",
        fetchable=False,
        notes=("Population-AVERAGE age-binned templates (4.5-18.5 y) with tissue "
               "priors -- a mean developmental curve, NOT inter-subject variance. "
               "Used as a population anchor / curve-shape prior; abstains if the "
               "NIfTI templates are not on disk. Place under "
               "aurora-data/nihpd_templates/."),
    ),
    "ixi": DatasetSpec(
        key="ixi",
        title="IXI healthy-adult brain MRI cohort",
        provider="Imperial College London / Brain Development",
        license="Creative Commons BY-SA 3.0",
        citation="IXI dataset, brain-development.org (Hammers Allen Institute).",
        subdir=config.IXI_DIR,
        kind="local_stats",
        fetchable=False,
        notes=("Adult overlap tail (ages ~20-86) for trajectory plateau sanity; "
               "NOT pediatric. Pointer."),
    ),
}


def get(key: str) -> DatasetSpec:
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {key!r}; known: {sorted(DATASETS)}")
    return DATASETS[key]
