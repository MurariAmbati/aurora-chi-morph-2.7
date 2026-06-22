"""Parser for FreeSurfer ``aseg.stats`` segmentation-statistics files.

``aseg.stats`` is the per-subject volumetric summary FreeSurfer writes for the
automatic subcortical segmentation. Two kinds of line carry the numbers we need:

* Header ``# Measure`` lines, e.g.::

      # Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial
        Volume, 1577087.123, mm^3

  -> a map ``abbrev -> value`` ({"eTIV": 1577087.123, "BrainSegVol": ...}).

* Structure rows::

      Index SegId NVoxels Volume_mm3 StructName normMean normStdDev ...

  -> a map ``StructName -> Volume_mm3``
  ({"Left-Cerebellum-Cortex": 64429.0, "Brain-Stem": 24188.0, ...}).

The parser is tolerant of FreeSurfer 5.1 / 6.0 / 7.x header differences and never
fabricates: a structure that is absent is simply not in the returned dict, and the
posterior-fossa measure layer abstains for any subject missing a required volume.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AsegStats:
    """Parsed contents of one ``aseg.stats``."""

    structures: dict[str, float] = field(default_factory=dict)   # StructName -> mm^3
    measures: dict[str, float] = field(default_factory=dict)     # abbrev -> value
    source: str = ""

    def vol(self, name: str) -> float | None:
        return self.structures.get(name)

    def measure(self, abbrev: str) -> float | None:
        return self.measures.get(abbrev)

    @property
    def etiv(self) -> float | None:
        # The intracranial-volume abbreviation varies across FreeSurfer versions:
        # FS 7.x -> "eTIV", FS 5.1 (ABIDE PCP) -> "ICV". Accept all known spellings.
        for k in ("eTIV", "EstimatedTotalIntraCranialVol", "ICV", "IntraCranialVol"):
            if k in self.measures:
                return self.measures[k]
        return None


def parse_aseg_stats(text: str, source: str = "") -> AsegStats:
    structures: dict[str, float] = {}
    measures: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if line.startswith("# Measure"):
            # "# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1.2e6, mm^3"
            body = line[len("# Measure"):].strip()
            parts = [p.strip() for p in body.split(",")]
            if len(parts) >= 4:
                abbrev = parts[1]
                val = _to_float(parts[-2])
                if val is not None:
                    measures[abbrev] = val
            continue
        if line.startswith("#") or not line.strip():
            continue
        cols = line.split()
        # data row: Index SegId NVoxels Volume StructName [norm stats...]
        if len(cols) >= 5:
            vol = _to_float(cols[3])
            name = cols[4]
            if vol is not None:
                structures[name] = vol
    return AsegStats(structures=structures, measures=measures, source=source)


def parse_aseg_file(path: str | Path) -> AsegStats:
    p = Path(path)
    return parse_aseg_stats(p.read_text(encoding="utf-8", errors="replace"), source=str(p))


def _to_float(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None
