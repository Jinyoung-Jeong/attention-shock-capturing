"""Check the shared physical inputs of Figures 3 and 7 and the 256-field evaluation."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "benchmarks"))
from check_benchmarks import draw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, help="Write Figure 7 inputs to a new CSV file.")
    args = ap.parse_args()
    accepted = []
    seed = 42
    while len(accepted) < 512:
        u = draw(seed)
        if np.max(np.abs(u)) >= 0.3:
            accepted.append((seed, u))
        seed += 1
    fields = np.stack([u for _, u in accepted])
    with np.load(STUDY / "benchmarks/ensemble_L1_original_fields.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(fields[:256], saved["initial"])
        np.testing.assert_array_equal([i for i, _ in accepted[:256]], saved["accepted_seeds"])
    right = np.roll(fields, -1, axis=1)
    mean = (fields+right)/2
    jump = np.abs(fields-right)
    smooth = (jump <= 0.02*jump.max(axis=1, keepdims=True)) & (abs(mean) > 1e-8)
    with np.load(STUDY / "transport/wave_classes.npz", allow_pickle=False) as wave:
        np.testing.assert_array_equal(np.repeat(np.arange(512), 256), wave["sample"])
        np.testing.assert_allclose(mean.ravel(), wave["mean_velocity"], rtol=0, atol=1e-14)
        scale = 1.6/np.abs(fields).max(axis=1, keepdims=True)
        np.testing.assert_allclose((abs(mean)*scale).ravel(), wave["target"], rtol=0, atol=1e-13)
    if smooth.sum() != 56220:
        raise ValueError("Smooth-interface count")
    print("512 reconstructed fields, 56,220 smooth faces, first 256 match the fixed ensemble.")
    if args.export:
        with args.export.open("x", encoding="utf8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["row", "seed", "cell", "sample_x", "initial_value"])
            for i, (seed, field) in enumerate(accepted[:3]):
                writer.writerows((i, seed, j, j/256, float(value)) for j, value in enumerate(field))


if __name__ == "__main__":
    main()
