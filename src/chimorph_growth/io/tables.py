"""Minimal dependency-free tidy-table helpers (CSV / JSON).

The cohort is small enough that we avoid a hard pandas dependency in the core
path: a cohort is a list of row-dicts plus a column order. (pandas is still used
opportunistically where available, e.g. statsmodels formula fits.)
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path


def write_csv(path: str | Path, rows: list[dict], columns: list[str] | None = None) -> None:
    rows = list(rows)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_csv_string(rows: list[dict], columns: list[str] | None = None) -> str:
    buf = io.StringIO()
    rows = list(rows)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _default(o):
    # numpy scalars / arrays -> plain python
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(f"not JSON serialisable: {type(o)}")
