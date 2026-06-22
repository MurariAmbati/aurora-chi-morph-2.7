"""NormativeBundle - the portable trained artifact.

Wraps a fitted ``NormativeModel`` together with its provenance (the sha256-anchored
list of every real ``aseg.stats`` it was trained on), the tool version, and the
governance posture, so a result can be reproduced and audited from one JSON file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..io.provenance import Provenance
from ..io.tables import read_json, write_json
from ..version import MODULE, POSTURE, SCHEMA_VERSION, __version__
from .normative import NormativeModel


@dataclass
class NormativeBundle:
    model: NormativeModel
    provenance: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "tool": "chi-morph-growth",
            "version": __version__,
            "module": MODULE,
            "posture": POSTURE,
            "research_use_only": True,
            "model": self.model.to_json(),
            "provenance": self.provenance,
            "info": self.info,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        write_json(p, self.to_json())
        return p

    @classmethod
    def from_json(cls, d: dict) -> NormativeBundle:
        return cls(model=NormativeModel.from_json(d["model"]),
                   provenance=d.get("provenance", {}), info=d.get("info", {}))

    @classmethod
    def load(cls, path: str | Path) -> NormativeBundle:
        return cls.from_json(read_json(path))


def build_bundle(model: NormativeModel, cohort, params: dict | None = None) -> NormativeBundle:
    prov = Provenance().capture_env()
    prov.params = params or {}
    for anchor in cohort.anchors()[:2000]:
        prov.add(anchor, role="aseg.stats")
    prov.notes.append(
        f"Trained on {len(cohort)} real subjects; {prov.n_present} aseg.stats anchored.")
    info = {
        "n_subjects": len(cohort),
        "cohort_summary": cohort.summary(),
        "measures": model.measures,
        "sex_bands_fitted": sorted({b for (_, b) in model.cells}),
    }
    return NormativeBundle(model=model, provenance=prov.to_json(), info=info)
