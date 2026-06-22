"""Clinical research layer: Chiari panel, subtyping, CSF flow, literature priors,
deviation-based case-control, and HBR-style transfer learning."""
from __future__ import annotations

import numpy as np

from chimorph_growth.clinical.chiari import (
    chiari_panel,
    crowded_spacious_subtype,
    pcf_ci_from_areas,
)
from chimorph_growth.clinical.csf_flow import csf_flow_available_for_aseg, score_csf_metrics
from chimorph_growth.clinical.deviation_study import deviation_study
from chimorph_growth.clinical.literature import LITERATURE, literature_catalog
from chimorph_growth.transfer import adapt_to_site, build_transfer_model


# --------------------------- literature ----------------------------------- #
def test_literature_catalog_has_citations():
    cat = literature_catalog()
    assert "pcf_crowdedness_index" in cat
    for v in cat.values():
        assert v["citation"]
    # PCF CI literature values match the paper (controls ~66%, CM-I ~79%)
    ci = LITERATURE["pcf_crowdedness_index"]
    assert 60 < ci.control_mean < 70 and 75 < ci.chiari_mean < 82


# --------------------------- Chiari panel --------------------------------- #
def test_pcf_ci_from_areas_scores_vs_literature():
    out = pcf_ci_from_areas(hindbrain_area=2400, pcf_area=3000)   # 80%
    assert out["available"]
    assert out["pcf_crowdedness_index"] == 80.0
    assert out["z_vs_control"] > 1.5                              # well above control mean
    assert out["subtype"]["label"] == "crowded"


def test_crowded_spacious_subtype_directions():
    # high PCF CI (CM-I-like) -> crowded; low (control-like) -> spacious
    assert crowded_spacious_subtype(pcf_ci=80.0).label == "crowded"
    assert crowded_spacious_subtype(pcf_ci=62.0).label == "spacious"
    # percentile fallback
    assert crowded_spacious_subtype(crowding_percentile=98).p_crowded > 0.5


def test_chiari_panel_abstains_without_extra_data(synth_model):
    measures = {"crowding_ratio": 0.86, "fourth_ventricle_vol": 1200}
    panel = chiari_panel(synth_model, 12.0, "M", measures)
    # computes what aseg supports, abstains (with literature refs) on the rest
    assert "volumetric_crowding" in panel.computed
    assert "pcf_bony_volume_ml" in panel.abstained
    assert "csf_flow" in panel.abstained
    assert panel.abstained["pcf_bony_volume_ml"]["literature"]["citation"]
    assert panel.subtype is not None


# --------------------------- CSF flow ------------------------------------- #
def test_csf_flow_scoring_and_abstain():
    assert csf_flow_available_for_aseg() is False
    out = score_csf_metrics({"peak_velocity_cranial": 12.0, "net_flow": 1.0})
    assert out["available"]
    m = out["metrics"]["peak_velocity_cranial"]
    assert m["z_vs_control"] > 0          # 12 cm/s is above control mean 8.3
    assert m["cm1_leaning"] is True       # closer to CM-I mean than control


# ----------------------- deviation study ---------------------------------- #
def test_deviation_study_detects_group_shift(synth_model):
    # build a 2-group cohort: 'control' centred on the reference, 'case' shifted down
    from chimorph_growth.data.cohort import Cohort, Subject
    rng = np.random.default_rng(0)
    co = Cohort()
    for i in range(120):
        age = float(rng.uniform(7, 19))
        # controls near the model median; cases with smaller cerebellum
        base = float(np.ravel(synth_model.cells[("cerebellum_vol", "all")].lms.value_at_centile(age, 50))[0])
        for grp, shift in (("control", 0.0), ("case", -12000.0)):
            co.add(Subject(f"{grp}{i}", age, "M", "S1", grp,
                           {"cerebellum_vol": base + shift + rng.normal(0, 4000)}))
    r = deviation_study(synth_model, co, "cerebellum_vol", group_a="case", group_b="control")
    assert r["available"]
    assert r["group_a"]["z_mean"] < r["group_b"]["z_mean"]    # cases deviate lower
    assert r["cohens_d"] < -0.3
    assert r["mannwhitney_p"] < 0.05


# --------------------------- transfer ------------------------------------- #
def test_transfer_adaptation_corrects_site_offset(synth_model):
    # a new site whose values are systematically offset -> raw z biased, adapted ~0
    rng = np.random.default_rng(1)
    age = rng.uniform(7, 19, 40)
    # pull the model median and add a +1.2-z site offset
    med = np.array([float(np.ravel(synth_model.cells[("cerebellum_vol", "all")].lms.value_at_centile(a, 50))[0])
                    for a in age])
    sd = 6000.0
    val = med + 1.2 * sd + rng.normal(0, sd, 40)             # offset cohort
    ad = adapt_to_site(synth_model, "cerebellum_vol", "all", age, val, site="NEW")
    assert ad is not None
    assert ad.gamma > 0.3                                    # detected the positive offset
    # adapted z of the calibration set is closer to 0 than raw
    ref = synth_model.cells[("cerebellum_vol", "all")].lms
    z_raw = np.ravel(ref.zscore(age, val))
    z_adj = ad.apply(z_raw)
    assert abs(float(np.mean(z_adj))) < abs(float(np.mean(z_raw)))


def test_build_transfer_model(synth_cohort, synth_model):
    tm = build_transfer_model(synth_model, synth_cohort, site="S1",
                              measures=("cerebellum_vol", "crowding_ratio"))
    assert "cerebellum_vol" in tm.adaptations
    out = tm.adapted_z(synth_model, "cerebellum_vol", "M", 12.0, 120000)
    assert "z_adapted" in out and out["adapted"]
