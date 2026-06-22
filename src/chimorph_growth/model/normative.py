"""The trained normative model - one fitted reference per (measure, sex).

For every posterior-fossa measure the model holds, per sex band (``M``/``F`` when a
sex has enough subjects, plus a pooled ``all``):

* a **NormativeCurve** (GPR mean + heteroscedastic SD) -> Gaussian z/percentile,
* an **LMS** model -> skew-aware centiles (the primary percentile), and
* **quantile-regression** centiles -> a distribution-free cross-check,

and, per measure (pooled, with sex as a covariate), a **MixedLM** that quantifies
the scanner (site) ICC and the sex effect, plus an optional **ComBat** harmoniser.

Scoring a subject picks the sex-specific reference when that cell was trainable and
otherwise falls back to the pooled ``all`` reference (recorded in the score). The
model serialises to plain JSON (dense grids, no pickled estimators) so a trained
reference is portable and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..measures.harmonize import HarmonizationModel, fit_combat
from ..measures.pf import MEASURES
from ..trajectory.curves import NormativeCurve, fit_normative_curve
from ..trajectory.forecast import forecast_trajectory
from ..trajectory.lms import STANDARD_CENTILES, LMSModel, fit_lms
from ..trajectory.mixedlm import MixedLMResult, fit_mixedlm
from ..trajectory.quantile import QuantileCentiles, fit_quantile_centiles
from ..trajectory.shash import SHASHModel, fit_shash
from ..zscore.score import CMSSVector, MeasureScore

MIN_SEX_N = 40        # below this, a sex cell falls back to the pooled 'all' reference
SEX_BANDS = ("M", "F", "all")


@dataclass
class MeasureModels:
    curve: NormativeCurve | None = None
    lms: LMSModel | None = None
    quantile: QuantileCentiles | None = None
    shash: SHASHModel | None = None


@dataclass
class NormativeModel:
    measures: list[str]
    cells: dict = field(default_factory=dict)          # (measure, sexband) -> MeasureModels
    mixedlm: dict = field(default_factory=dict)        # measure -> MixedLMResult
    harmonization: dict = field(default_factory=dict)  # measure -> HarmonizationModel
    meta: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)         # multivariate / pf_age (advanced)

    # ------------------------------------------------------------------ #
    # reference selection
    # ------------------------------------------------------------------ #
    def _band_for(self, measure: str, sex: str) -> str:
        if sex in ("M", "F") and (measure, sex) in self.cells:
            mm = self.cells[(measure, sex)]
            if mm.lms is not None or mm.curve is not None:
                return sex
        return "all"

    def has(self, measure: str, sex: str = "all") -> bool:
        band = self._band_for(measure, sex)
        mm = self.cells.get((measure, band))
        return bool(mm and (mm.lms or mm.curve))

    # ------------------------------------------------------------------ #
    # scoring
    # ------------------------------------------------------------------ #
    def score(self, measure: str, age: float, sex: str, value: float,
              extreme_z: float = 2.0) -> MeasureScore | None:
        band = self._band_for(measure, sex)
        mm = self.cells.get((measure, band))
        if not mm or (mm.lms is None and mm.curve is None):
            return None
        spec = MEASURES.get(measure)
        label = spec.label if spec else measure
        unit = spec.unit if spec else ""

        f = lambda x: float(np.ravel(x)[0])  # noqa: E731

        # primary = LMS (skew-aware); fall back to Gaussian curve if no LMS
        if mm.lms is not None:
            z = f(mm.lms.zscore(age, value))
            pct = f(mm.lms.percentile(age, value))
            in_support = mm.lms.in_support(age)
            method = "lms"
        else:
            z = f(mm.curve.zscore(age, value))
            pct = f(mm.curve.percentile(age, value))
            in_support = mm.curve.in_support(age)
            method = "gaussian-curve"

        if mm.curve is not None:
            zg = f(mm.curve.zscore(age, value))
            pg = f(mm.curve.percentile(age, value))
        else:
            zg, pg = z, pct

        pq = None
        if mm.quantile is not None:
            pq = f(mm.quantile.percentile(age, value))

        psh = zsh = None
        if mm.shash is not None:
            zsh = f(mm.shash.zscore(age, value))
            psh = f(mm.shash.percentile(age, value))

        band_vals = {}
        ref = mm.lms or mm.curve
        for c in STANDARD_CENTILES:
            try:
                band_vals[int(c)] = round(f(ref.value_at_centile(age, c)), 6)
            except Exception:
                pass

        return MeasureScore(
            measure=measure, label=label, age_years=float(age), sex=sex, value=float(value),
            unit=unit, percentile=pct, z=z, percentile_gaussian=pg, z_gaussian=zg,
            percentile_quantile=pq, percentile_shash=psh, z_shash=zsh,
            centile_band=band_vals, method=method,
            sex_curve_used=band, in_support=in_support,
            extreme=bool(abs(z) > extreme_z), note="" if in_support else "age outside reference support",
        )

    def cmss(self, subject_id: str, age: float, sex: str,
             measures: dict[str, float]) -> CMSSVector:
        """Assemble the per-subject normative deviation vector across all measures."""
        scores = []
        for m, v in measures.items():
            if v is None or not np.isfinite(v):
                continue
            s = self.score(m, age, sex, v)
            if s is not None:
                scores.append(s)
        return CMSSVector(subject_id=subject_id, age_years=float(age), sex=sex, scores=scores)

    # ------------------------------------------------------------------ #
    # multivariate / PF-age (advanced; require model fit with advanced=True)
    # ------------------------------------------------------------------ #
    def mahalanobis(self, cmss: CMSSVector) -> dict | None:
        """Integrated multivariate deviation (Mahalanobis) from a scored subject."""
        mv_json = self.extras.get("multivariate")
        if not mv_json:
            return None
        from ..multivariate.joint import MultivariateNormative
        mv = MultivariateNormative.from_json(mv_json)
        z_by = {sc.measure: sc.z for sc in cmss.scores}
        out = mv.mahalanobis(z_by)
        if out.get("available"):
            out["modes"] = mv.project_modes(z_by)
        return out

    def pf_age(self, measures: dict[str, float], age: float) -> dict | None:
        """PF-age and PF-age gap from the stored brain-age model."""
        ba_json = self.extras.get("pf_age")
        if not ba_json:
            return None
        from ..analysis.brainage import BrainAgeModel
        return BrainAgeModel.from_json(ba_json).gap(measures, age)

    # ------------------------------------------------------------------ #
    # forecasting
    # ------------------------------------------------------------------ #
    def forecast(self, measure: str, age: float, sex: str, value: float, **kw):
        band = self._band_for(measure, sex)
        mm = self.cells.get((measure, band))
        ref = (mm.lms or mm.curve) if mm else None
        if ref is None:
            return None
        return forecast_trajectory(ref, measure, band, age, value, **kw)

    # ------------------------------------------------------------------ #
    # centile table (for plotting / report)
    # ------------------------------------------------------------------ #
    def centile_table(self, measure: str, sex: str = "all",
                      centiles=STANDARD_CENTILES) -> dict | None:
        band = self._band_for(measure, sex)
        mm = self.cells.get((measure, band))
        ref = (mm.lms or mm.curve) if mm else None
        if ref is None:
            return None
        grid = ref.age_grid
        f = lambda x: [float(v) for v in np.ravel(x)]  # noqa: E731
        return {
            "measure": measure, "sex_band": band,
            "age_grid": [round(float(a), 3) for a in grid],
            "centiles": {int(c): [round(v, 6) for v in f(ref.value_at_centile(grid, c))]
                         for c in centiles},
        }

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_json(self) -> dict:
        cells = {}
        for (m, b), mm in self.cells.items():
            cells[f"{m}|{b}"] = {
                "curve": mm.curve.to_json() if mm.curve else None,
                "lms": mm.lms.to_json() if mm.lms else None,
                "quantile": mm.quantile.to_json() if mm.quantile else None,
                "shash": mm.shash.to_json() if mm.shash else None,
            }
        return {
            "schema": "chimorph-growth/normative-model/1",
            "measures": self.measures,
            "cells": cells,
            "mixedlm": {m: r.to_json() for m, r in self.mixedlm.items()},
            "harmonization": {m: h.to_json() for m, h in self.harmonization.items()},
            "meta": self.meta,
            "extras": self.extras,
        }

    @classmethod
    def from_json(cls, d: dict) -> NormativeModel:
        cells = {}
        for key, v in d.get("cells", {}).items():
            m, b = key.split("|", 1)
            cells[(m, b)] = MeasureModels(
                curve=NormativeCurve.from_json(v["curve"]) if v.get("curve") else None,
                lms=LMSModel.from_json(v["lms"]) if v.get("lms") else None,
                quantile=QuantileCentiles.from_json(v["quantile"]) if v.get("quantile") else None,
                shash=SHASHModel.from_json(v["shash"]) if v.get("shash") else None,
            )
        mixedlm = {}
        for m, r in d.get("mixedlm", {}).items():
            mixedlm[m] = _mixedlm_from_json(r)
        harmonization = {}
        for m, h in d.get("harmonization", {}).items():
            harmonization[m] = HarmonizationModel(
                measure=h["measure"], grand_mean=h["grand_mean"], pooled_sd=h["pooled_sd"],
                site_gamma=h["site_gamma"], site_delta=h["site_delta"])
        return cls(measures=d["measures"], cells=cells, mixedlm=mixedlm,
                   harmonization=harmonization, meta=d.get("meta", {}),
                   extras=d.get("extras", {}))


def _mixedlm_from_json(r: dict) -> MixedLMResult:
    return MixedLMResult(
        measure=r["measure"], sex_ref=r["sex_ref"], n=r["n"], n_sites=r["n_sites"],
        age_grid=np.asarray(r["age_grid"], float), mu_grid=np.asarray(r["mu_grid"], float),
        sex_effect=r["sex_effect"], sex_effect_p=r["sex_effect_p"],
        site_var=r["site_var"], resid_var=r["resid_var"], icc=r["icc"],
        converged=r["converged"],
    )


# ---------------------------------------------------------------------- #
# fitting
# ---------------------------------------------------------------------- #
def fit_normative_model(cohort, measures: list[str] | None = None,
                        harmonize: bool = False, fit_quantile: bool = True,
                        fit_shash_model: bool = True, advanced: bool = False,
                        progress=None) -> NormativeModel:
    """Fit the full normative model from a real cohort.

    ``fit_shash_model`` adds the SHASH (skew+kurtosis) arm per cell. ``advanced``
    additionally fits the multivariate (Mahalanobis) model and the PF-age model and
    stores them on the model for the analytics layer."""
    present = set(cohort.measures_present())
    measures = [m for m in (measures or list(MEASURES.keys())) if m in present]
    model = NormativeModel(measures=measures)

    for mi, m in enumerate(measures):
        # per measure: MixedLM (pooled) + optional harmonisation
        a, y, site, sx = cohort.arrays(m)
        if len(a) >= 20 and len(set(site.tolist())) >= 2:
            mlm = fit_mixedlm(m, a, y, site, sx)
            if mlm is not None:
                model.mixedlm[m] = mlm
        if harmonize and len(a) >= 30 and len(set(site.tolist())) >= 3:
            try:
                hmodel, _ = fit_combat(m, a, y, site, sx)
                model.harmonization[m] = hmodel
            except Exception:
                pass

        # per (measure, sex band): curve + LMS + quantile centiles
        for band in SEX_BANDS:
            if band == "all":
                aa, yy, _, _ = cohort.arrays(m)
            else:
                aa, yy, _, _ = cohort.arrays(m, sex=band)
                if len(aa) < MIN_SEX_N:
                    continue
            mm = MeasureModels()
            mm.curve = fit_normative_curve(m, band, aa, yy)
            mm.lms = fit_lms(m, band, aa, yy)
            if fit_quantile:
                mm.quantile = fit_quantile_centiles(m, band, aa, yy)
            if fit_shash_model:
                mm.shash = fit_shash(m, band, aa, yy, curve=mm.curve)
            if mm.curve or mm.lms:
                model.cells[(m, band)] = mm
        if progress:
            progress(mi + 1, len(measures), m)

    model.meta = {
        "cohort": cohort.summary(),
        "n_subjects": len(cohort),
        "measures_modelled": measures,
        "harmonized": harmonize,
        "min_sex_n": MIN_SEX_N,
        "notes": list(cohort.notes),
    }

    if advanced:
        _fit_advanced(model, cohort)
    return model


def _fit_advanced(model: NormativeModel, cohort) -> None:
    """Fit the multivariate (Mahalanobis) and PF-age models onto ``model.extras``."""
    from ..analysis.brainage import fit_pf_age
    from ..multivariate.joint import fit_multivariate
    try:
        mv = fit_multivariate(cohort, model)
        if mv is not None:
            model.extras["multivariate"] = mv.to_json()
    except Exception:
        pass
    try:
        ba = fit_pf_age(cohort)
        if ba is not None:
            model.extras["pf_age"] = ba.to_json()
    except Exception:
        pass
