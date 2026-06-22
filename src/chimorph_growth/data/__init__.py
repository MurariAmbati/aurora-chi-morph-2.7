"""Real-data acquisition + cohort assembly (fetch-or-abstain)."""
from __future__ import annotations

from .abide import build_cohort, ingest_local_stats, select_file_ids
from .aseg import AsegStats, parse_aseg_file, parse_aseg_stats
from .cohort import Cohort, Subject
from .manifest import data_manifest
from .registry import DATASETS, DatasetSpec, get

__all__ = [
    "DATASETS", "DatasetSpec", "get",
    "AsegStats", "parse_aseg_stats", "parse_aseg_file",
    "Cohort", "Subject",
    "build_cohort", "select_file_ids", "ingest_local_stats",
    "data_manifest",
]
