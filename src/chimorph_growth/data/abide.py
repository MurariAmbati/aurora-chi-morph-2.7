"""Build a real cohort from ABIDE phenotypic + per-subject FreeSurfer aseg.stats.

Pipeline: read the phenotypic table (age / sex / site / diagnosis, keyed by the
FILE_ID that names each subject's derivative directory) -> for each subject parse
the on-disk ``aseg.stats`` -> derive posterior-fossa measures -> assemble a
``Cohort``. Every row is anchored to the real file it came from. Subjects whose
``aseg.stats`` is absent are skipped (abstain), never imputed.
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..measures.pf import derive_pf_measures
from .aseg import parse_aseg_file
from .cohort import Cohort, Subject
from .fetch import aseg_dest, pheno_path
from .registry import DATASETS

_MISSING = {"", "-9999", "-999", "N/A", "n/a", "nan", "NaN"}
# ABIDE DX_GROUP: 1 = autism, 2 = control.
_DX_MAP = {"1": "asd", "2": "control"}
_SEX_MAP = {"1": "M", "2": "F"}            # ABIDE codes 1=male, 2=female


def _read_pheno(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str) -> float | None:
    v = (row.get(key) or "").strip()
    if v in _MISSING:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def select_file_ids(key: str = "abide_i", *, age_max: float | None = None,
                    age_min: float | None = None, max_subjects: int | None = None,
                    controls_only: bool = False) -> list[dict]:
    """Return phenotypic rows (with usable FILE_ID) matching the filters, sorted by
    age then site so a capped subset still spans the age range and sites evenly."""
    spec = DATASETS[key]
    pp = pheno_path(spec)
    if not pp.exists():
        return []
    rows = _read_pheno(pp)
    picked: list[dict] = []
    for r in rows:
        fid = (r.get("FILE_ID") or "").strip()
        if not fid or fid == "no_filename":
            continue
        age = _f(r, "AGE_AT_SCAN")
        if age is None:
            continue
        if age_min is not None and age < age_min:
            continue
        if age_max is not None and age > age_max:
            continue
        dx = _DX_MAP.get((r.get("DX_GROUP") or "").strip(), "")
        if controls_only and dx != "control":
            continue
        picked.append({
            "file_id": fid,
            "age": age,
            "sex": _SEX_MAP.get((r.get("SEX") or "").strip(), "U"),
            "site": (r.get("SITE_ID") or "").strip() or "UNKNOWN",
            "dx": dx,
        })
    # Even spread across the age range when capping: interleave by site, sort by age.
    picked.sort(key=lambda d: (round(d["age"], 1), d["site"]))
    if max_subjects is not None and len(picked) > max_subjects:
        idx = [round(i * (len(picked) - 1) / (max_subjects - 1)) for i in range(max_subjects)]
        picked = [picked[i] for i in sorted(set(idx))]
    return picked


def build_cohort(key: str = "abide_i", *, age_max: float | None = None,
                 age_min: float | None = None, max_subjects: int | None = None,
                 controls_only: bool = False,
                 require_measures: tuple[str, ...] = ("cerebellum_vol", "crowding_ratio")) -> Cohort:
    """Assemble a real cohort from on-disk ABIDE derivatives.

    Only subjects whose ``aseg.stats`` is present *and* yields the required
    measures are admitted; the rest are skipped (counted in the cohort notes)."""
    spec = DATASETS[key]
    rows = select_file_ids(key, age_max=age_max, age_min=age_min,
                           max_subjects=max_subjects, controls_only=controls_only)
    cohort = Cohort()
    n_no_stats = 0
    n_no_measures = 0
    for r in rows:
        dest = aseg_dest(spec, r["file_id"])
        if not dest.exists():
            n_no_stats += 1
            continue
        stats = parse_aseg_file(dest)
        measures = derive_pf_measures(stats)
        if any(m not in measures for m in require_measures):
            n_no_measures += 1
            continue
        cohort.add(Subject(
            subject_id=r["file_id"], age_years=r["age"], sex=r["sex"],
            site=r["site"], dx_group=r["dx"], measures=measures,
            source=key, anchor=str(dest),
        ))
    cohort.notes.append(
        f"{key}: admitted {len(cohort)} subjects; skipped {n_no_stats} without "
        f"aseg.stats on disk, {n_no_measures} lacking required measures."
    )
    return cohort


def ingest_local_stats(key: str, pheno_csv: str | Path, stats_root: str | Path,
                       file_id_col: str = "FILE_ID") -> Cohort:
    """Generic ingest for ABIDE-II / IXI / user data: a phenotypic CSV plus a tree
    of ``<file_id>/stats/aseg.stats`` under ``stats_root``. Same Subject schema."""
    rows = _read_pheno(Path(pheno_csv))
    root = Path(stats_root)
    cohort = Cohort()
    for r in rows:
        fid = (r.get(file_id_col) or "").strip()
        if not fid:
            continue
        cand = root / fid / "stats" / "aseg.stats"
        if not cand.exists():
            continue
        stats = parse_aseg_file(cand)
        measures = derive_pf_measures(stats)
        if "cerebellum_vol" not in measures:
            continue
        age = _f(r, "AGE_AT_SCAN") or _f(r, "age") or _f(r, "Age")
        if age is None:
            continue
        sex_raw = (r.get("SEX") or r.get("sex") or "").strip()
        sex = _SEX_MAP.get(sex_raw, sex_raw.upper()[:1] or "U")
        cohort.add(Subject(
            subject_id=fid, age_years=age, sex=sex if sex in ("M", "F") else "U",
            site=(r.get("SITE_ID") or r.get("site") or key).strip(),
            dx_group=_DX_MAP.get((r.get("DX_GROUP") or "").strip(), ""),
            measures=measures, source=key, anchor=str(cand),
        ))
    cohort.notes.append(f"{key}: ingested {len(cohort)} local subjects.")
    return cohort
