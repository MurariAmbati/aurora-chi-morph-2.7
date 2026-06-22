"""Paths and cache configuration.

The data cache defaults to ``./aurora-data`` under the current working directory
(git-ignored) and can be redirected with the ``CHIMORPH_DATA`` environment
variable. Trained artifacts default to ``./derivatives``. Both are created lazily.
"""
from __future__ import annotations

import os
from pathlib import Path

# Subdirectory keys (kept here so registry + fetch + manifest agree).
ABIDE_I_DIR = "abide_i"
ABIDE_II_DIR = "abide_ii"
NIHPD_DIR = "nihpd_templates"
IXI_DIR = "ixi"
OPENNEURO_DIR = "openneuro"


def data_root() -> Path:
    root = Path(os.environ.get("CHIMORPH_DATA", "aurora-data")).expanduser()
    return root


def data_dir(subdir: str = "") -> Path:
    d = data_root() / subdir if subdir else data_root()
    return d


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def derivatives_dir() -> Path:
    d = Path(os.environ.get("CHIMORPH_DERIVATIVES", "derivatives")).expanduser()
    return d


def cache_dir(subdir: str = "") -> Path:
    return data_dir(subdir)
