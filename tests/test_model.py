"""NormativeModel: fit, score, CMSS vector, forecast, serialisation, bundle."""
from __future__ import annotations

import json

import numpy as np

from chimorph_growth.model.bundle import NormativeBundle, build_bundle
from chimorph_growth.model.normative import NormativeModel


def test_model_fits_all_measures(synth_model):
    for m in ("cerebellum_vol", "crowding_ratio", "brainstem_vol"):
        assert synth_model.has(m, "all")
    # sex-specific cells exist for the well-populated measure
    assert ("cerebellum_vol", "M") in synth_model.cells


def test_score_statement_and_band(synth_model):
    sc = synth_model.score("cerebellum_vol", 12.0, "M", 120000.0)
    assert sc is not None
    assert 0 <= sc.percentile <= 100
    assert "percentile" in sc.statement()
    assert set(sc.centile_band).issuperset({3, 50, 97})


def test_score_extreme_flag(synth_model):
    # very small value -> low percentile, extreme flag, but NOT pathology language
    sc = synth_model.score("cerebellum_vol", 12.0, "M", 60000.0)
    assert sc.percentile < 10
    assert sc.z < -1.5


def test_cmss_vector(synth_model):
    cm = synth_model.cmss("X", 11.0, "F",
                          {"cerebellum_vol": 110000, "brainstem_vol": 21000,
                           "crowding_ratio": 0.86})
    assert len(cm.scores) >= 2
    assert np.isfinite(cm.mean_abs_z)
    assert np.isfinite(cm.max_abs_z)


def test_sex_fallback_to_all(synth_model):
    # unknown sex 'U' falls back to the pooled 'all' reference, recorded in score
    sc = synth_model.score("cerebellum_vol", 12.0, "U", 120000.0)
    assert sc is not None
    assert sc.sex_curve_used == "all"


def test_forecast_from_model(synth_model):
    fc = synth_model.forecast("crowding_ratio", 10.0, "M", 0.86, horizons=(1, 2, 5))
    assert fc is not None
    assert len(fc.points) == 3


def test_model_json_roundtrip(synth_model):
    d = json.loads(json.dumps(synth_model.to_json()))
    m2 = NormativeModel.from_json(d)
    s1 = synth_model.score("cerebellum_vol", 12.0, "M", 120000.0)
    s2 = m2.score("cerebellum_vol", 12.0, "M", 120000.0)
    assert abs(s1.z - s2.z) < 1e-3


def test_bundle_save_load(tmp_path, synth_model, synth_cohort):
    b = build_bundle(synth_model, synth_cohort)
    p = b.save(tmp_path / "bundle.json")
    b2 = NormativeBundle.load(p)
    assert b2.model.measures == synth_model.measures
    assert b2.info["n_subjects"] == len(synth_cohort)


def test_centile_table(synth_model):
    t = synth_model.centile_table("cerebellum_vol", "all")
    assert t and "age_grid" in t and 50 in t["centiles"]
    assert len(t["age_grid"]) == len(t["centiles"][50])
