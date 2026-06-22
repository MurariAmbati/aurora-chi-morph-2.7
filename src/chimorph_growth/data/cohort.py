"""Unified cohort model: subjects x posterior-fossa measures x covariates.

A ``Subject`` carries the real covariates needed for normative modelling -- age
(years), sex, acquisition site (the scanner / random-effect grouping), and
diagnosis group -- plus the PF measures derived from that subject's real
``aseg.stats``. A ``Cohort`` is a bag of subjects with convenience extractors that
hand a fitter clean, finite, sorted arrays for one measure.

The cohort is source-agnostic: ABIDE-I, ABIDE-II and any user-supplied FreeSurfer
stats land in the same structure, so the trajectory layer never knows which
repository a row came from (only the ``site`` label, which it uses as a random
effect / harmonisation key).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Subject:
    subject_id: str
    age_years: float
    sex: str                       # "M" | "F" | "U"
    site: str
    dx_group: str = ""             # e.g. "control" | "asd" | ""
    measures: dict[str, float] = field(default_factory=dict)
    source: str = ""               # dataset key
    anchor: str = ""               # path to the aseg.stats this row came from

    def to_row(self) -> dict:
        r = {
            "subject_id": self.subject_id, "age_years": round(self.age_years, 4),
            "sex": self.sex, "site": self.site, "dx_group": self.dx_group,
            "source": self.source,
        }
        for k, v in self.measures.items():
            r[k] = float(v)
        return r


@dataclass
class Cohort:
    subjects: list[Subject] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- size / iteration ------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.subjects)

    def add(self, s: Subject) -> None:
        self.subjects.append(s)

    # -- filtering -------------------------------------------------------- #
    def filter(self, *, age_min: float | None = None, age_max: float | None = None,
               sex: str | None = None, sites: set[str] | None = None,
               dx_group: str | None = None, controls_only: bool = False) -> Cohort:
        out = []
        for s in self.subjects:
            if age_min is not None and s.age_years < age_min:
                continue
            if age_max is not None and s.age_years > age_max:
                continue
            if sex is not None and s.sex != sex:
                continue
            if sites is not None and s.site not in sites:
                continue
            if dx_group is not None and s.dx_group != dx_group:
                continue
            if controls_only and s.dx_group not in ("control", "td", "hc", "typical"):
                continue
            out.append(s)
        return Cohort(subjects=out, notes=list(self.notes))

    # -- extraction ------------------------------------------------------- #
    def arrays(self, measure: str, sex: str | None = None):
        """Return (age, value, site, sex) arrays for subjects with finite measure."""
        ages, vals, sites, sexes = [], [], [], []
        for s in self.subjects:
            if sex is not None and s.sex != sex:
                continue
            v = s.measures.get(measure)
            if v is None or not np.isfinite(v):
                continue
            if not np.isfinite(s.age_years):
                continue
            ages.append(s.age_years)
            vals.append(float(v))
            sites.append(s.site)
            sexes.append(s.sex)
        return (np.asarray(ages, float), np.asarray(vals, float),
                np.asarray(sites, object), np.asarray(sexes, object))

    def measures_present(self) -> list[str]:
        keys: set[str] = set()
        for s in self.subjects:
            keys.update(s.measures.keys())
        return sorted(keys)

    def sites(self) -> list[str]:
        return sorted({s.site for s in self.subjects})

    def anchors(self) -> list[str]:
        return [s.anchor for s in self.subjects if s.anchor]

    # -- summary ---------------------------------------------------------- #
    def summary(self) -> dict:
        ages = np.array([s.age_years for s in self.subjects if np.isfinite(s.age_years)])
        by_sex: dict[str, int] = {}
        for s in self.subjects:
            by_sex[s.sex] = by_sex.get(s.sex, 0) + 1
        return {
            "n": len(self.subjects),
            "n_sites": len(self.sites()),
            "sites": self.sites(),
            "age_min": float(ages.min()) if len(ages) else None,
            "age_max": float(ages.max()) if len(ages) else None,
            "age_mean": float(ages.mean()) if len(ages) else None,
            "by_sex": by_sex,
            "measures": self.measures_present(),
        }

    def to_rows(self) -> list[dict]:
        return [s.to_row() for s in self.subjects]
