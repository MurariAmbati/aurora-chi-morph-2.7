"""Per-subject normative scoring data model.

A ``MeasureScore`` turns a raw measurement into an age/sex-referenced statement:
the z-score and percentile, plus the surrounding centile band, the method used, and
an honest in-support flag. We deliberately report *three* percentiles - the LMS
percentile (primary; skew-aware), a plain-Gaussian percentile, and the
quantile-regression percentile - so disagreement between them is visible rather
than hidden behind a single number.

The phrasing helper produces exactly the sentence the brief asks for, e.g.
"tonsil/crowding value is the 96th percentile for a 9.0-year-old male", while the
governance layer guarantees that sentence never crosses into a diagnosis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class MeasureScore:
    measure: str
    label: str
    age_years: float
    sex: str
    value: float
    unit: str
    percentile: float                 # primary (LMS)
    z: float                          # primary (LMS)
    percentile_gaussian: float
    z_gaussian: float
    percentile_quantile: float | None
    percentile_shash: float | None = None     # SHASH (skew+kurtosis) cross-check
    z_shash: float | None = None
    centile_band: dict = field(default_factory=dict)   # nearest reference centiles
    method: str = "lms"
    sex_curve_used: str = ""          # "M"/"F"/"all"
    in_support: bool = True
    extreme: bool = False             # |z| > 2 (descriptive tail flag, NOT pathology)
    note: str = ""

    def statement(self) -> str:
        ordinal = _ordinal(round(self.percentile))
        sexword = {"M": "male", "F": "female"}.get(self.sex, "subject")
        supp = "" if self.in_support else " [age outside reference support - extrapolated]"
        return (f"{self.label} = {self.value:.4g} {self.unit}: {ordinal} percentile "
                f"for a {self.age_years:.1f}-year-old {sexword} (z = {self.z:+.2f}){supp}")

    def to_json(self) -> dict:
        d = asdict(self)
        d["statement"] = self.statement()
        return d


@dataclass
class CMSSVector:
    """The 'pediatric CMSS components' - a subject's normative deviation across all
    posterior-fossa measures. A descriptive multivariate position in the reference
    distribution, NOT a clinical severity score."""

    subject_id: str
    age_years: float
    sex: str
    scores: list[MeasureScore] = field(default_factory=list)

    @property
    def mean_abs_z(self) -> float:
        zs = [abs(s.z) for s in self.scores if s.z == s.z]
        return float(sum(zs) / len(zs)) if zs else float("nan")

    @property
    def max_abs_z(self) -> float:
        zs = [abs(s.z) for s in self.scores if s.z == s.z]
        return float(max(zs)) if zs else float("nan")

    def extreme_measures(self) -> list[str]:
        return [s.measure for s in self.scores if s.extreme]

    def to_json(self) -> dict:
        return {
            "subject_id": self.subject_id, "age_years": self.age_years, "sex": self.sex,
            "mean_abs_z": self.mean_abs_z, "max_abs_z": self.max_abs_z,
            "extreme_measures": self.extreme_measures(),
            "components": [s.to_json() for s in self.scores],
        }


def _ordinal(n: int) -> str:
    n = int(n)
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"
