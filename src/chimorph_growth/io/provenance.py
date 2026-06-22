"""Provenance + checksums - fetch-or-abstain bookkeeping.

Every real input that contributes to a reported number (each ``aseg.stats`` file,
the phenotypic table) is recorded with a sha256 and byte count so a fitted
normative model can be re-derived and audited. Nothing is fabricated: a missing
file is reported ``present=false`` rather than back-filled. Adapted from the
CHI-MORPH 2.6 provenance kernel.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..version import __version__


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class Anchor:
    """A single real file a result depends on."""

    path: str
    present: bool
    bytes: int | None = None
    sha256: str | None = None
    role: str = ""

    @classmethod
    def of(cls, path: str | os.PathLike, role: str = "") -> Anchor:
        p = Path(path)
        if p.exists() and p.is_file():
            return cls(path=str(p), present=True, bytes=p.stat().st_size,
                       sha256=sha256_file(p), role=role)
        return cls(path=str(p), present=False, role=role)


@dataclass
class Provenance:
    """Provenance manifest for one emission / trained model."""

    tool: str = "chi-morph-growth"
    version: str = __version__
    module: str = "2.7"
    anchors: list[Anchor] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, path: str | os.PathLike, role: str = "") -> Anchor:
        a = Anchor.of(path, role=role)
        self.anchors.append(a)
        return a

    def capture_env(self) -> Provenance:
        self.env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
        for mod in ("numpy", "scipy", "sklearn", "statsmodels"):
            try:
                m = __import__(mod)
                self.env[mod] = getattr(m, "__version__", "?")
            except Exception:
                pass
        return self

    @property
    def all_present(self) -> bool:
        return all(a.present for a in self.anchors)

    @property
    def missing(self) -> list[str]:
        return [a.path for a in self.anchors if not a.present]

    @property
    def n_present(self) -> int:
        return sum(1 for a in self.anchors if a.present)

    def to_json(self) -> dict[str, object]:
        return {
            "tool": self.tool,
            "version": self.version,
            "module": self.module,
            "all_present": self.all_present,
            "n_anchors": len(self.anchors),
            "n_present": self.n_present,
            "missing": self.missing[:50],
            "anchors": [asdict(a) for a in self.anchors[:500]],
            "params": self.params,
            "env": self.env,
            "notes": self.notes,
        }

    def dumps(self) -> str:
        return json.dumps(self.to_json(), indent=2, sort_keys=True)
