"""aseg parser + PF measure derivation + skull-base landmark geometry."""
from __future__ import annotations

import math

import numpy as np
import pytest
from tests.conftest import SAMPLE_ASEG

from chimorph_growth.data.aseg import parse_aseg_stats
from chimorph_growth.measures.pf import MEASURES, derive_pf_measures
from chimorph_growth.measures.skullbase import (
    skullbase_available_for_aseg,
    skullbase_from_landmarks,
)


def test_parse_structures_and_measures():
    a = parse_aseg_stats(SAMPLE_ASEG)
    assert a.vol("Brain-Stem") == 24188.0
    assert a.vol("Left-Cerebellum-Cortex") == 64429.0
    assert a.measure("ICV") == 1500000.0
    # ICV is recognised as eTIV across FreeSurfer versions
    assert a.etiv == 1500000.0


def test_derive_measures_values():
    a = parse_aseg_stats(SAMPLE_ASEG)
    m = derive_pf_measures(a)
    cer = 13968 + 64429 + 15375 + 65731
    assert m["cerebellum_vol"] == pytest.approx(cer)
    assert m["brainstem_vol"] == 24188.0
    assert m["pf_tissue_vol"] == pytest.approx(cer + 24188.0)
    assert m["pf_contents_vol"] == pytest.approx(cer + 24188.0 + 1174.0)
    # crowding ratio in (0,1], tissue-dominated
    assert 0.9 < m["crowding_ratio"] <= 1.0
    # eTIV-normalised fractions present because ICV is in the header
    assert "cerebellum_frac" in m and 0 < m["cerebellum_frac"] < 1


def test_measures_abstain_when_missing():
    # drop brain-stem -> tissue/contents/crowding cannot be computed
    txt = "\n".join(ln for ln in SAMPLE_ASEG.splitlines() if "Brain-Stem" not in ln)
    m = derive_pf_measures(parse_aseg_stats(txt))
    assert "cerebellum_vol" in m
    assert "brainstem_vol" not in m
    assert "crowding_ratio" not in m       # abstains rather than guessing


def test_measure_registry_complete():
    for key in ("cerebellum_vol", "crowding_ratio", "pf_contents_vol"):
        assert key in MEASURES
        assert MEASURES[key].unit


def test_skullbase_from_landmarks():
    # a simple sagittal-plane construction with known geometry
    lm = {
        "basion": (0.0, 0.0, 0.0),
        "opisthion": (-35.0, 0.0, 0.0),
        "dens_tip": (2.0, -5.0, 0.0),
        "clivus_top": (5.0, 40.0, 0.0),
        "clivus_base": (1.0, 2.0, 0.0),
    }
    res = skullbase_from_landmarks(lm)
    assert res.available
    m = res.to_measures()
    assert "clivo_axial_angle" in m
    assert 0 < m["clivo_axial_angle"] < 180
    assert math.isfinite(m["wackenheim_offset_mm"])


def test_skullbase_abstains_without_landmarks():
    res = skullbase_from_landmarks({"basion": (0, 0, 0)})
    assert not res.available
    assert skullbase_available_for_aseg() is False
