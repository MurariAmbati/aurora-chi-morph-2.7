"""CLI parser/commands and the FastAPI service (skipped if FastAPI absent)."""
from __future__ import annotations

import pytest

from chimorph_growth.cli import build_parser, cmd_data_status


def test_cli_parser_builds():
    ap = build_parser()
    args = ap.parse_args(["score", "--age", "9", "--sex", "M",
                          "--measure", "cerebellum_vol", "--value", "100000"])
    assert args.age == 9.0 and args.measure == "cerebellum_vol"


def test_cli_data_status_runs(capsys):
    class A:
        json = False
    rc = cmd_data_status(A())
    out = capsys.readouterr().out
    assert rc == 0
    assert "abide_i" in out


fastapi = pytest.importorskip("fastapi")


@pytest.fixture()
def client(tmp_path, synth_model, synth_cohort):
    from fastapi.testclient import TestClient

    from chimorph_growth import api
    from chimorph_growth.model.bundle import build_bundle
    b = build_bundle(synth_model, synth_cohort)
    # synthetic fixtures have no on-disk anchors; simulate a real provenance count
    # so the provenance gate (which correctly fails-closed on zero anchors) passes.
    b.provenance["n_present"] = len(synth_cohort)
    p = b.save(tmp_path / "b.json")
    api._BUNDLE_PATH = str(p)
    api._bundle = None
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["research_use_only"] is True


def test_score_endpoint_governed(client):
    r = client.post("/score", json={"age_years": 12.0, "sex": "M",
                                    "measures": {"cerebellum_vol": 120000}})
    assert r.status_code == 200
    body = r.json()
    assert body["allowed"]
    assert body["prohibited"]["clean"]


def test_forecast_endpoint(client):
    r = client.post("/forecast", json={"measure": "crowding_ratio", "age_years": 10.0,
                                       "sex": "M", "value": 0.86})
    assert r.status_code == 200
    assert "points" in r.json()


def test_centiles_endpoint(client):
    r = client.get("/centiles/cerebellum_vol?sex=all")
    assert r.status_code == 200
    assert "centiles" in r.json()
