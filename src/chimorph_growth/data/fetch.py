"""Fetch-or-abstain acquisition for the real datasets.

ABIDE-I is pulled from the public ``fcp-indi`` S3 bucket over plain HTTPS with no
credentials: first the phenotypic table, then per-subject ``aseg.stats`` for the
requested FILE_IDs. Downloads are cached on disk; an already-present file is not
re-fetched. Subjects whose FreeSurfer output is absent on the server (HTTP 404)
are skipped and reported, never fabricated.

Concurrency is a small bounded thread pool - the files are tiny (~8 KB each) so
the bottleneck is round-trip latency, not bandwidth.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .registry import DATASETS, DatasetSpec

_UA = {"User-Agent": "chimorph-growth/2.7 (research; fetch-or-abstain)"}


@dataclass
class FetchStatus:
    key: str
    present: bool
    detail: str
    n_files: int = 0

    def to_json(self) -> dict:
        return {"key": self.key, "present": self.present,
                "detail": self.detail, "n_files": self.n_files}


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return r.read()


def _get_to(url: str, dest: Path, timeout: int = 120) -> bool:
    """Download ``url`` to ``dest``. Returns False on HTTP 404 (absent on server)."""
    try:
        data = _get(url, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


# --------------------------------------------------------------------------- #
# ABIDE phenotypic table
# --------------------------------------------------------------------------- #
def pheno_path(spec: DatasetSpec) -> Path:
    return spec.dir() / "phenotypic.csv"


def fetch_pheno(key: str = "abide_i", force: bool = False, timeout: int = 120) -> Path | None:
    spec = DATASETS[key]
    if not spec.pheno_url:
        return None
    dest = pheno_path(spec)
    if dest.exists() and not force:
        return dest
    data = _get(spec.pheno_url, timeout=timeout)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


# --------------------------------------------------------------------------- #
# Per-subject aseg.stats
# --------------------------------------------------------------------------- #
def aseg_dest(spec: DatasetSpec, file_id: str) -> Path:
    return spec.dir() / file_id / "stats" / "aseg.stats"


def fetch_aseg_one(file_id: str, key: str = "abide_i", force: bool = False,
                   timeout: int = 60) -> tuple[str, bool]:
    """Fetch one subject's aseg.stats. Returns (file_id, present)."""
    spec = DATASETS[key]
    dest = aseg_dest(spec, file_id)
    if dest.exists() and not force:
        return file_id, True
    url = spec.stats_url_template.format(file_id=file_id)
    ok = _get_to(url, dest, timeout=timeout)
    return file_id, ok


def fetch_aseg_many(file_ids: list[str], key: str = "abide_i", force: bool = False,
                    workers: int = 8, timeout: int = 60,
                    progress=None) -> dict[str, bool]:
    """Fetch many subjects concurrently. Returns {file_id: present}."""
    out: dict[str, bool] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_aseg_one, fid, key, force, timeout): fid for fid in file_ids}
        for fut in as_completed(futs):
            fid = futs[fut]
            try:
                _, ok = fut.result()
            except Exception:
                ok = False
            out[fid] = ok
            done += 1
            if progress and (done % 25 == 0 or done == len(file_ids)):
                progress(done, len(file_ids), sum(out.values()))
    return out


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def status(key: str) -> FetchStatus:
    spec = DATASETS[key]
    root = spec.dir()
    if not root.exists():
        return FetchStatus(key, False, f"directory absent: {root}", 0)
    if spec.kind in ("abide_pcp", "local_stats"):
        n = sum(1 for _ in root.rglob("aseg.stats"))
        has_pheno = pheno_path(spec).exists()
        present = n > 0
        detail = f"{n} aseg.stats on disk" + (", phenotypic.csv present" if has_pheno else "")
        return FetchStatus(key, present, detail or "empty", n)
    if spec.kind == "local_templates":
        n = sum(1 for _ in root.rglob("*.nii*"))
        return FetchStatus(key, n > 0, f"{n} NIfTI templates on disk" if n else "empty", n)
    return FetchStatus(key, False, "unknown kind", 0)


def status_all() -> list[FetchStatus]:
    return [status(k) for k in DATASETS]


def is_available(key: str) -> bool:
    return status(key).present
