"""Centile fan-chart figures (optional; requires matplotlib).

Plots the normative centile fan (P3-P97) for a measure/sex against age, optionally
overlaying one subject's point. Import is lazy so the core package never depends on
matplotlib.
"""
from __future__ import annotations

from pathlib import Path


def plot_centile_fan(model, measure: str, sex: str = "all", subject=None,
                     out_path: str | None = None, centiles=(3, 10, 25, 50, 75, 90, 97)):
    """Render a centile fan chart. ``subject`` is an optional (age, value) tuple.
    Returns the output path, or None if matplotlib is unavailable / no curve."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    table = model.centile_table(measure, sex, centiles=centiles)
    if table is None:
        return None
    import numpy as np
    age = np.asarray(table["age_grid"], float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in centiles:
        vals = np.asarray(table["centiles"][int(c)], float)
        lw = 2.0 if c == 50 else 1.0
        ax.plot(age, vals, lw=lw, label=f"P{c}")
    if subject is not None:
        ax.scatter([subject[0]], [subject[1]], color="black", zorder=5, s=40,
                   label="subject")
    from ..measures.pf import MEASURES
    spec = MEASURES.get(measure)
    ax.set_xlabel("age (years)")
    ax.set_ylabel(f"{spec.label if spec else measure} ({spec.unit if spec else ''})")
    ax.set_title(f"Normative centiles - {measure} ({table['sex_band']})  [RESEARCH USE ONLY]")
    ax.legend(fontsize=7, ncol=4, loc="best")
    fig.tight_layout()
    out = out_path or f"derivatives/centiles_{measure}_{table['sex_band']}.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
