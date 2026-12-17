"""Verify the archived rarefaction–shock solutions and reconstruct their reference."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ("identity", "uniform_all_heads", "zero_all_context", "fixed_initial_weights",
        "input_scale_0.75", "input_scale_1.25")
CASES = list(itertools.product((-0.25, 0.0, 0.25), (1.0, 2.0), (1/32, 1/16)))
SCHEDULES = (0.4, 0.8, 1.6)
N = 256


def check(ok, label):
    if not ok:
        raise ValueError(label)


def schedule(case, target):
    speed, jump, gap = CASES[case]
    t_hit = 2 * gap / jump
    x = (np.arange(N) + 0.5) / N
    initial = np.where(x < 0.5-gap, speed, np.where(x < 0.5, speed+jump/2, speed-jump/2))
    steps = 4 * math.ceil((2*t_hit * N * np.abs(initial).max()) / (4*target))
    return initial, np.linspace(0, 2*t_hit, steps+1), 2*t_hit*N/steps


def front(case, t):
    speed, jump, gap = CASES[case]
    t_hit = 2 * gap / jump
    if t <= t_hit:
        return 0.5 + speed*t
    return 0.5-gap + (speed-jump/2)*t + jump*math.sqrt(t_hit*t)


def reference(initial, times):
    """Cell averages from the periodic Hopf–Lax potential of piecewise constant data."""
    n = initial.size
    edges = np.arange(n+1) / n
    boundaries = np.r_[0, np.flatnonzero(np.diff(initial)) + 1, n]
    primitive = np.r_[0, np.cumsum(initial) / n]
    reach = math.ceil(times[-1] * np.abs(initial).max()) + 1
    copies = np.arange(-reach, reach+1)
    starts = boundaries[:-1]
    left = (copies[:, None] + edges[starts]).ravel()
    right = (copies[:, None] + edges[boundaries[1:]]).ravel()
    slope = np.tile(initial[starts], len(copies))
    base = (copies[:, None] * primitive[-1] + primitive[starts]).ravel()
    values = [initial]
    for t in times[1:]:
        foot = np.clip(edges[:, None] - t*slope, left, right)
        potential = base + slope*(foot-left) + (edges[:, None]-foot)**2/(2*t)
        values.append(n*np.diff(potential.min(axis=1)))
    return np.stack(values)


def archives():
    manifest = json.loads((ROOT / "COMPLETE.json").read_text(encoding="utf8"))
    hashes = manifest["output_sha256"]
    check(len(hashes) == 36, "Expected 36 history archives")
    for case, target in itertools.product(range(len(CASES)), SCHEDULES):
        path = ROOT / f"case{case}_cfl{target:g}.npz"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name], path.name)
        yield case, target, path


def main():
    check(tuple(json.loads((ROOT/"MODEL.json").read_text(encoding="utf8"))["arms"]) == ARMS,
          "Arm ordering changed")
    with (ROOT/"rollouts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(int(r["case"]), float(r["target_cfl"]), r["arm"]): r for r in rows}
    check(len(lookup) == len(rows) == 216, "Rollout coverage")
    failed = []
    max_ref, max_drift = 0.0, 0.0
    for case, target, path in archives():
        initial, times, lam = schedule(case, target)
        with np.load(path, allow_pickle=False) as data:
            check(float(data["lam"]) == lam and float(data["target_cfl"]) == target, path.name)
            np.testing.assert_array_equal(data["initial"], initial)
            np.testing.assert_array_equal(data["times"], times)
            exact = reference(initial, times)
            np.testing.assert_allclose(exact, data["reference"], rtol=0, atol=2e-11)
            max_ref = max(max_ref, float(np.max(abs(exact-data["reference"]))))
            states, alive, w = data["states"], data["alive"], data["weights"]
            check(states.shape == (len(times), 6, N), path.name)
            check(w.shape == (len(times)-1, 6, 3, 6, 4), path.name)
            np.testing.assert_allclose(w.sum(axis=-2), 1, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(alive, np.isfinite(states).all(axis=-1))
            np.testing.assert_array_equal(states[0], np.tile(initial, (6, 1)))
            for j, arm in enumerate(ARMS):
                row = lookup[case, target, arm]
                valid = alive[:, j]
                first = -1 if valid.all() else int(np.flatnonzero(~valid)[0])
                check(first == int(row["first_failure_index"]), row)
                check((row["complete"] == "True") == bool(valid.all()), row)
                check(int(row["steps"]) == len(times)-1, row)
                drift = float(np.max(abs(states[valid, j].mean(axis=-1)-initial.mean())))
                max_drift = max(max_drift, drift)
                check(abs(drift-float(row["max_mass_drift"])) < 1e-11, row)
                if first != -1:
                    failed.append((case, target, arm, first))
                    continue
                rms = np.sqrt(np.mean((states[-1, j]-exact[-1])**2)) / CASES[case][1]
                check(np.isclose(rms, float(row["final_rms_over_A"]), rtol=1e-11, atol=1e-11), row)
    check(failed == [(5, 1.6, "zero_all_context", 20)], failed)
    print(f"36 histories, 215/216 completed. Failure {failed[0]}.")
    print(f"Max reference difference {max_ref:.3g}, max archived mean drift {max_drift:.3g}.")


if __name__ == "__main__":
    main()
