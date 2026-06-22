"""Train the normative model end-to-end and save a bundle + cohort report.

Usage:
    python scripts/train_normative.py [--validate] [--harmonize] [--age-max 22]

Assumes the real cohort is on disk (run scripts/fetch_abide.py first). Writes
derivatives/normative_bundle.json and derivatives/cohort_report.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chimorph_growth.io.tables import write_json  # noqa: E402
from chimorph_growth.pipeline import TrainConfig, train  # noqa: E402
from chimorph_growth.report.cohort_report import (  # noqa: E402
    cohort_report,
    render_cohort_report_text,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--age-max", type=float, default=22.0)
    ap.add_argument("--harmonize", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--out", default="derivatives/normative_bundle.json")
    args = ap.parse_args()

    cfg = TrainConfig(age_max=args.age_max, controls_only=True,
                      harmonize=args.harmonize, validate=args.validate)
    t0 = time.time()

    def prog(i, n, m):
        print(f"  fit [{i}/{n}] {m}", flush=True)

    print("training ...", flush=True)
    bundle = train(cfg, progress=prog)
    bundle.save(args.out)
    rep = cohort_report(bundle.model, validation=bundle.info.get("validation"))
    write_json("derivatives/cohort_report.json", rep)
    print("\n" + render_cohort_report_text(rep))
    print(f"\nsaved bundle -> {args.out}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
