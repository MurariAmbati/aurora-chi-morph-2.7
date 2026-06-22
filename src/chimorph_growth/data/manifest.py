"""Data manifest - fetch-or-abstain status of every registered dataset.

Reports, for each dataset, whether it is present on this host, how many real
derivative files were found, its license and citation, and whether the tool can
auto-fetch it. Absent datasets are POINTER (loader wired) rather than fabricated.
"""
from __future__ import annotations

from .fetch import status
from .registry import DATASETS


def data_manifest() -> dict[str, object]:
    datasets = []
    n_real = 0
    for key, spec in DATASETS.items():
        st = status(key)
        if st.present:
            n_real += 1
        datasets.append({
            "key": key,
            "title": spec.title,
            "provider": spec.provider,
            "license": spec.license,
            "citation": spec.citation,
            "status": "REAL" if st.present else "POINTER",
            "fetchable": spec.fetchable,
            "n_files": st.n_files,
            "detail": st.detail,
            "notes": spec.notes,
        })
    return {
        "summary": {
            "real": n_real, "pointer": len(datasets) - n_real, "total": len(datasets),
        },
        "datasets": datasets,
    }
