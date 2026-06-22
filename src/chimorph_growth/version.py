"""Version + pinned non-autonomy invariants for CHI-MORPH module 2.7.

These flags are compile-time constants read by the governance layer and are NEVER
toggled at runtime. ``SYNTHETIC_DATA_ENABLED = False`` is the real-data-only
invariant: no field that contributes to a reported normative number (a fitted
curve, a centile, a z-score) may originate from fabricated subjects. Closed-form
*oracle* checks in ``validate/`` synthesise data on purpose to test the fitters,
but those numbers are never emitted as if they described a real cohort.
"""
from __future__ import annotations

__version__ = "2.7.2"

MODULE = "2.7"
MODULE_NAME = "pediatric posterior-fossa normative growth trajectories"
TOOL = "chi-morph-growth"
SCHEMA_VERSION = "chimorph-growth/1"

# --- pinned invariants (do not toggle at runtime) ---
SYNTHETIC_DATA_ENABLED = False          # real-data-only for reported numbers
AUTONOMOUS = False                       # non-autonomous, RUO
WEIGHTS_LEARNED_FROM_OUTCOMES = False    # normative, descriptive only; no outcome/diagnosis target
RESEARCH_USE_ONLY = True

POSTURE = "RUO-non-autonomous"
