"""Fetch the real ABIDE-I cohort (phenotypic + per-subject aseg.stats).

Usage:
    python scripts/fetch_abide.py [--max N] [--controls-only] [--workers W]

Pulls the phenotypic table then the FreeSurfer aseg.stats for the selected
subjects from the public fcp-indi S3 bucket (no credentials). Idempotent: already
-downloaded files are skipped. Subjects absent on the server are reported, not
fabricated.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chimorph_growth.data import (
    abide,  # noqa: E402
    fetch,  # noqa: E402
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=None, help="cap number of subjects")
    ap.add_argument("--age-max", type=float, default=None)
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    print("[1/2] fetching ABIDE-I phenotypic table ...", flush=True)
    pp = fetch.fetch_pheno("abide_i")
    print(f"      -> {pp}")

    rows = abide.select_file_ids("abide_i", age_max=args.age_max,
                                 max_subjects=args.max, controls_only=args.controls_only)
    file_ids = [r["file_id"] for r in rows]
    print(f"[2/2] fetching {len(file_ids)} aseg.stats (workers={args.workers}) ...", flush=True)

    t0 = time.time()

    def prog(done, total, ok):
        dt = time.time() - t0
        print(f"      {done}/{total}  present={ok}  ({dt:.0f}s)", flush=True)

    res = fetch.fetch_aseg_many(file_ids, workers=args.workers, progress=prog)
    present = sum(res.values())
    print(f"done: {present}/{len(file_ids)} present on server, "
          f"{len(file_ids) - present} absent (abstained).")
    st = fetch.status("abide_i")
    print(f"status: {st.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
