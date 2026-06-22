"""Provenance/checksums, dataset registry/manifest, cohort utilities."""
from __future__ import annotations

from chimorph_growth.data.cohort import Cohort, Subject
from chimorph_growth.data.manifest import data_manifest
from chimorph_growth.data.registry import DATASETS, get
from chimorph_growth.io.provenance import Anchor, Provenance, sha256_bytes


def test_sha256_bytes_stable():
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc")
    assert sha256_bytes(b"abc") != sha256_bytes(b"abd")


def test_anchor_missing_file(tmp_path):
    a = Anchor.of(tmp_path / "nope.stats", role="aseg.stats")
    assert not a.present and a.sha256 is None


def test_anchor_present_file(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("hello")
    a = Anchor.of(p)
    assert a.present and a.bytes == 5 and a.sha256


def test_provenance_roundtrip(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x")
    prov = Provenance().capture_env()
    prov.add(p, role="aseg.stats")
    j = prov.to_json()
    assert j["n_present"] == 1
    assert j["all_present"]


def test_registry_has_abide_and_pointers():
    assert "abide_i" in DATASETS
    assert get("abide_i").fetchable
    # at least one honest pointer
    assert any(not d.fetchable for d in DATASETS.values())


def test_manifest_reports_status():
    man = data_manifest()
    assert man["summary"]["total"] == len(DATASETS)
    keys = {d["key"] for d in man["datasets"]}
    assert "abide_i" in keys


def test_cohort_filter_and_arrays():
    co = Cohort()
    for i in range(20):
        co.add(Subject(f"S{i}", age_years=5 + i, sex="M" if i % 2 else "F",
                       site="A" if i < 10 else "B", dx_group="control",
                       measures={"cerebellum_vol": 100000 + 1000 * i}))
    sub = co.filter(age_min=10, sex="M")
    assert all(s.age_years >= 10 and s.sex == "M" for s in sub.subjects)
    a, y, site, sx = co.arrays("cerebellum_vol")
    assert len(a) == 20
    assert set(co.sites()) == {"A", "B"}
