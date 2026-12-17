"""Check the complete release manifest and reproduce metrics from the archived study data."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import runpy
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent
TASKS = (
    "history/check_history.py",
    "history/check_inputs.py",
    "metrology/check_windows.py",
    "motion/check_motion.py",
    "transport/check_transport.py",
    "motion/figure5.py",
    "benchmarks/check_benchmarks.py",
    "response/check_response.py",
)


def verify_manifest():
    paths = set()
    for line in (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path in paths:
            raise ValueError(f"Unexpected path {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Different content in {name}")
        paths.add(path)
    required = {STUDY / item for item in TASKS} | {Path(__file__).resolve()}
    if not paths.issuperset(required):
        raise ValueError("Missing study scripts in the manifest")
    print(f"SHA-256 verified for {len(paths)} files.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hashes-only", action="store_true", help="Check release integrity without NumPy.")
    ap.add_argument("--verbose", action="store_true", help="Print complete per-check results.")
    args = ap.parse_args()
    verify_manifest()
    if args.hashes_only:
        return
    try:
        import numpy  # noqa: F401  (the data checks need it; the hash check does not)
    except ImportError:
        sys.exit("The data checks need NumPy: python -m pip install numpy\n"
                 "(or add --hashes-only to check the files alone).")
    if not __debug__:
        raise RuntimeError("Use the default Python optimizer settings for all checks.")
    for relative in TASKS:
        path = STUDY / relative
        argv, search = sys.argv, sys.path[:]
        report = io.StringIO()
        try:
            sys.argv = [str(path)]
            with contextlib.redirect_stdout(report):
                runpy.run_path(str(path), run_name="__main__")
        except (Exception, SystemExit):
            print(report.getvalue())
            raise
        finally:
            sys.argv = argv
            sys.path[:] = search
        print(f"Checked {relative}", flush=True)
        if args.verbose:
            print(report.getvalue().strip())
    print("Data checks complete. One last-decimal difference in the archived table:")
    print("Table XX, Full adjacent-state median: 0.0156894914490718 rounds to 0.015689, archive 0.015690.")
    print("This run uses stored trajectories, fit records and timings. No training, full refit or neural replay.")


if __name__ == "__main__":
    main()
