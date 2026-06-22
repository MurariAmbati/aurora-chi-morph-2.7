"""FastAPI service for chi-morph-growth (CHI-MORPH 2.7).

Serves a trained normative bundle: data status, governed per-subject scoring,
forecasting, centile tables and the cohort report. Every scoring response goes
through the governance composer (gates + prohibited-language scanner + audit), so
the API cannot emit an ungoverned percentile.

NOTE: this module intentionally does NOT use ``from __future__ import annotations``.
Pydantic resolves model field annotations at class-definition time; deferred
annotations break the Optional/Union fields here. RESEARCH USE ONLY.
"""
import os

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except Exception as e:  # pragma: no cover
    raise RuntimeError("FastAPI/pydantic not installed; pip install 'chimorph-growth[api]'") from e

from .governance import AuditLog, compose_subject_emission
from .model.bundle import NormativeBundle
from .report.card import render_card_json
from .version import MODULE
from .version import __version__ as VERSION

_BUNDLE_PATH = os.environ.get("CHIMORPH_BUNDLE", "derivatives/normative_bundle.json")
_bundle: NormativeBundle | None = None
_audit = AuditLog()

app = FastAPI(title="chi-morph-growth", version=VERSION,
              description="Pediatric posterior-fossa normative growth trajectories. RESEARCH USE ONLY.")


def _get_bundle() -> NormativeBundle:
    global _bundle
    if _bundle is None:
        if not os.path.exists(_BUNDLE_PATH):
            raise HTTPException(503, f"no trained bundle at {_BUNDLE_PATH}; train one first "
                                     "(chi-morph-growth fit). The tool abstains rather than fabricate.")
        _bundle = NormativeBundle.load(_BUNDLE_PATH)
    return _bundle


class ScoreRequest(BaseModel):
    age_years: float
    sex: str = "all"
    subject_id: str = "subject"
    measures: dict[str, float] | None = None
    measure: str | None = None
    value: float | None = None


class ForecastRequest(BaseModel):
    measure: str
    age_years: float
    sex: str = "all"
    value: float
    horizons: list[float] = [1, 2, 3, 5]


@app.get("/health")
def health():
    return {"tool": "chi-morph-growth", "version": VERSION, "module": MODULE,
            "research_use_only": True, "bundle_loaded": os.path.exists(_BUNDLE_PATH)}


@app.get("/data-status")
def data_status():
    from .data.manifest import data_manifest
    return data_manifest()


@app.get("/measures")
def measures():
    from .measures.pf import MEASURES
    return {k: {"label": v.label, "unit": v.unit, "description": v.description}
            for k, v in MEASURES.items()}


@app.post("/score")
def score(req: ScoreRequest):
    model = _get_bundle().model
    if req.measures:
        measures = req.measures
    elif req.measure is not None and req.value is not None:
        measures = {req.measure: req.value}
    else:
        raise HTTPException(422, "provide 'measures' dict or 'measure'+'value'")
    cm = model.cmss(req.subject_id, req.age_years, req.sex, measures)
    em = compose_subject_emission(cm, model, provenance=_get_bundle().provenance, audit=_audit)
    card = render_card_json(em, cm)
    # enrich with the integrated multivariate + PF-age analytics when available
    mh = model.mahalanobis(cm)
    if mh and mh.get("available"):
        card["multivariate"] = mh
    pa = model.pf_age(measures, req.age_years)
    if pa:
        card["pf_age"] = pa
    return card


@app.post("/multivariate")
def multivariate(req: ScoreRequest):
    """Integrated multivariate (Mahalanobis) deviation across measures."""
    model = _get_bundle().model
    if not req.measures:
        raise HTTPException(422, "provide a 'measures' dict")
    cm = model.cmss(req.subject_id, req.age_years, req.sex, req.measures)
    mh = model.mahalanobis(cm)
    if mh is None:
        raise HTTPException(404, "model has no multivariate component (fit with advanced=True)")
    return mh


@app.post("/pf-age")
def pf_age(req: ScoreRequest):
    """Morphometric PF-age and the PF-age gap."""
    model = _get_bundle().model
    if not req.measures:
        raise HTTPException(422, "provide a 'measures' dict")
    pa = model.pf_age(req.measures, req.age_years)
    if pa is None:
        raise HTTPException(404, "model has no PF-age component (fit with advanced=True)")
    return pa


class ChiariRequest(BaseModel):
    age_years: float
    sex: str = "all"
    measures: dict[str, float]
    hindbrain_area: float | None = None
    pcf_area: float | None = None
    csf_metrics: dict[str, float] | None = None


@app.post("/chiari")
def chiari(req: ChiariRequest):
    """Chiari morphometric panel + crowded/spacious subtype (literature-grounded)."""
    from .clinical.chiari import chiari_panel
    areas = None
    if req.hindbrain_area and req.pcf_area:
        areas = {"hindbrain_area": req.hindbrain_area, "pcf_area": req.pcf_area}
    panel = chiari_panel(_get_bundle().model, req.age_years, req.sex, req.measures,
                         areas=areas, csf_metrics=req.csf_metrics)
    return panel.to_json()


@app.get("/subtype")
def subtype(pcf_ci: float | None = None, crowding_percentile: float | None = None):
    """Crowded-vs-spacious posterior from an areal PCF CI or a crowding percentile."""
    from .clinical.chiari import crowded_spacious_subtype
    return crowded_spacious_subtype(pcf_ci=pcf_ci, crowding_percentile=crowding_percentile).to_json()


@app.get("/literature")
def literature():
    """Literature reference catalog (PCF crowdedness, bony volume, CSF flow, ...)."""
    from .clinical.literature import literature_catalog
    return literature_catalog()


@app.get("/extreme/{measure}")
def extreme(measure: str, centile: float = 99.0, age: float = 12.0, sex: str = "all"):
    """GPD extreme-value centile vs the model extrapolation."""
    model = _get_bundle().model
    band = model._band_for(measure, sex)
    cell = model.cells.get((measure, band))
    ref = (cell.shash or cell.lms or cell.curve) if cell else None
    if ref is None:
        raise HTTPException(404, f"no reference for {measure!r}")
    import numpy as np
    return {"measure": measure, "centile": centile, "age": age,
            "model_value": float(np.ravel(ref.value_at_centile(age, centile))[0])}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    fc = _get_bundle().model.forecast(req.measure, req.age_years, req.sex, req.value,
                                      horizons=tuple(req.horizons))
    if fc is None:
        raise HTTPException(404, f"no reference for measure {req.measure!r}; abstaining.")
    return fc.to_json()


@app.get("/centiles/{measure}")
def centiles(measure: str, sex: str = "all"):
    table = _get_bundle().model.centile_table(measure, sex)
    if table is None:
        raise HTTPException(404, f"no reference for {measure!r}/{sex!r}; abstaining.")
    return table


@app.get("/report")
def report():
    from .report.cohort_report import cohort_report
    b = _get_bundle()
    return cohort_report(b.model, validation=b.info.get("validation"))


def serve(host: str = "127.0.0.1", port: int = 8470):  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host=host, port=port)
