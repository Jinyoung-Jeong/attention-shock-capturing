"""Reproduce Appendix C front calibration from the packaged histories.

The default audit uses the Python standard library. Add --example, --refit
or --refit-motion for numerical fits from cell averages (NumPy required).
All result comparisons are read-only. See README.md for units and limits.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "history"
SELECTED = HERE.parent / "motion" / "selected"
WIDTHS = (4, 6, 8)
COURANT = (0.4, 0.8, 1.6)
CASES = tuple(itertools.product((-0.25, 0.0, 0.25), (1.0, 2.0), (1/32, 1/16)))
ARMS = (0, 4, 5)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def records(path, fields):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = tuple(float(row[field]) for field in fields)
            require(key not in result and all(map(math.isfinite, key)), f"Invalid key {key}")
            result[key] = row
    return result


def check_tables():
    """Recount the two error gates. The stored CSVs lack a search-bound flag."""
    synthetic = records(HERE / "synthetic_kink.csv", ("nx", "phase", "slope", "kink_distance", "width"))
    reference = records(HERE / "all_reference.csv", ("case", "cfl", "index", "width"))
    for rows, flag, size, expected, field in (
        (synthetic, "passes", 1296, {128: 420, 256: 426, 512: 432}, "nx"),
        (reference, "calibrated", 4956, {0.4: 2721, 0.8: 1412, 1.6: 775}, "cfl"),
    ):
        require(len(rows) == size, f"Expected {size} {field} windows")
        passed = Counter()
        maxima = [0., 0.]
        for key, row in rows.items():
            pos, state = (float(row[k]) for k in ("position_error", "trace_error"))
            require(all(math.isfinite(v) and v >= 0 for v in (pos, state)), f"Bad error {key}")
            accepted = pos <= .2 and state <= .04
            require(str(accepted) == row[flag], f"Error gates disagree for {key}")
            if accepted:
                passed[float(row[field])] += 1
            maxima = [max(maxima[0], pos), max(maxima[1], state)]
        require(passed == expected, f"Passed windows by {field}: {passed}")
        if flag == "passes":
            require([round(v, 3) for v in maxima] == [.051, .083], "Synthetic maxima")
        print(f"Archived {flag}: {sum(passed.values())}/{size}. "
              f"Max errors across all rows: {maxima[0]:.8g} cells, {maxima[1]:.8g} A")
    return synthetic, reference


def check_histories():
    names = {f"case{i}_cfl{c:g}.npz" for i in range(len(CASES)) for c in COURANT}
    hashes = json.loads((HERE / "history_sha256.json").read_text(encoding="utf-8"))
    require(set(hashes) == names, "Expected 12 cases at three time-step schedules")
    for name in sorted(names):
        require(hashlib.sha256((HISTORY / name).read_bytes()).hexdigest() == hashes[name],
                f"History digest differs: {name}")
    print("Verified the SHA-256 digests of 36 histories.")


def design(width, x, kink):
    """Integrate the two plateau/linear branches over unit cells."""
    import numpy as np

    a = np.arange(-width, width)[None, :]
    b = a + 1
    x = x[:, None]
    kink = kink[:, None]
    end = np.minimum(b, x)
    start = np.maximum(a, x)
    left = np.maximum(end - a, 0)
    right = np.maximum(b - start, 0)
    ramp = np.where(left > 0, (np.minimum(end - kink, 0)**2 - np.minimum(a - kink, 0)**2)/2, 0)
    right_moment = np.where(right > 0, ((b - x)**2 - (start - x)**2)/2, 0)
    matrix = np.stack([left, ramp, right, right_moment], axis=-1)
    return matrix, np.linalg.pinv(matrix)


@lru_cache(maxsize=6)
def coarse(width, hinge):
    import numpy as np

    x = np.linspace(-1.9, 1.9, 39)
    if hinge:
        x, fraction = np.meshgrid(x, np.linspace(0, 1, 25), indexing="ij")
        kink = -width + (x + width) * fraction
        x, kink = x.ravel(), kink.ravel()
    else:
        kink = x
    return x, kink, design(width, x, kink)


def branch_fit(u, expected, width, hinge=False):
    """Fit one model. Expected position only localizes the search for a downward jump."""
    import numpy as np

    faces = np.arange(1, len(u))
    near = faces[np.abs(faces / len(u) - expected) < .06]
    seed = near[np.argmax(u[near - 1] - u[near])]
    y = u[seed - width:seed + width]
    require(len(y) == 2 * width and np.isfinite(y).all(), "Invalid front window")
    x, kink, operators = coarse(width, hinge)
    for scale in (.12, .04, .012, .004, .0012, .0004, .00012, None):
        matrix, pinv = operators
        coefficients = pinv @ y
        mse = np.mean((np.einsum("pij,pj->pi", matrix, coefficients) - y)**2, axis=1)
        keep = np.argsort(mse)[:5]
        if scale is None:
            best = keep[0]
            return dict(x=(seed + x[best])/len(u), ul=coefficients[best, 0],
                        ur=coefficients[best, 2], rms=np.sqrt(mse[best]),
                        kink=(seed + kink[best])/len(u), bound=bool(abs(x[best]) > 1.975))
        offsets = np.array([-scale, 0., scale])
        trials = x[keep, None] + offsets
        if hinge:
            x = np.clip(np.repeat(trials, 3, axis=1).ravel(), -1.999, 1.999)
            kink = np.clip((kink[keep, None] + np.tile(2*offsets, 3)).ravel(), -width, x)
        else:
            x = np.clip(trials.ravel(), -1.999, 1.999)
            kink = x
        operators = design(width, x, kink)


def selected_fit(u, expected, width):
    """Choose between two affine traces and a free left kink."""
    import numpy as np

    simple = branch_fit(u, expected, width, False)
    kink = branch_fit(u, expected, width, True)
    n = 2 * width
    floor = (1e-4 * max(np.ptp(u), 1e-8))**2

    def score(fit, count):
        return n * np.log(max(fit["rms"]**2, floor)) + count * np.log(n)

    return simple if score(simple, 5) <= score(kink, 6) else kink


def exact(case, t):
    """Analytic shock position, two one-sided states and speed."""
    import numpy as np

    mean, amplitude, gap = CASES[case]
    arrival = 2 * gap / amplitude
    right = mean - amplitude/2
    if t <= arrival:
        x = .5 + mean * t
        left = mean + amplitude/2
    else:
        origin = .5 - gap
        x = origin + right * t + amplitude * np.sqrt(arrival * t)
        left = (x - origin)/t
    return x, left, right, (left + right)/2


def calibrate(u, width, truth, amplitude):
    estimate = selected_fit(u, truth[0], width)
    pos = abs(estimate["x"] - truth[0]) * len(u)
    state = max(abs(estimate["ul"] - truth[1]), abs(estimate["ur"] - truth[2])) / amplitude
    return pos, state, bool(pos <= .2 and state <= .04 and not estimate["bound"])


def synthetic_windows():
    import numpy as np

    for n, phase, slope, gap in itertools.product(
            (128, 256, 512), np.linspace(.03, .97, 16), (0., 2., 8.), (0., 1.5, 3.5)):
        x = (n//2 + phase)/n
        kink = x - gap/n
        a = np.arange(n)/n
        b = a + 1/n
        end = np.minimum(b, x)
        ramp = np.where(end > a, (np.minimum(end - kink, 0)**2 - np.minimum(a - kink, 0)**2)/2, 0)
        u = n * (.75 * np.maximum(end-a, 0) + slope*ramp - .25 * np.maximum(b-np.maximum(a, x), 0))
        for w in WIDTHS:
            yield (n, phase, slope, gap, w), calibrate(u, w, (x, .75, -.25), 1.)


def reference_windows(cases):
    import numpy as np

    for case, c in cases:
        _, amplitude, gap = CASES[case]
        with np.load(HISTORY / f"case{case}_cfl{c:g}.npz", allow_pickle=False) as data:
            times, reference = data["times"], data["reference"]
        require(reference.shape == (len(times), 256) and times[0] == 0 and
                np.all(np.diff(times) > 0), f"Unexpected reference shape or times in {case}, {c}")
        for i, t in enumerate(times):
            for w in WIDTHS:
                yield (case, c, i, w), calibrate(reference[i], w, exact(case, t), amplitude)


def compare_windows(computed, archived, flag):
    require(computed.keys() == archived.keys(), f"Window keys differ for {flag}")
    max_errors = [0., 0.]
    for key, (pos, state, accepted) in computed.items():
        row = archived[key]
        require(str(accepted) == row[flag], f"Decision differs at {flag} {key}")
        for i, name in enumerate(("position_error", "trace_error")):
            error = abs((pos, state)[i] - float(row[name]))
            require(math.isfinite(error), f"Nonfinite {name} at {key}")
            max_errors[i] = max(max_errors[i], error)
    print(f"Refit {flag}: {len(archived)} decisions agree. "
          f"Largest differences: {max_errors[0]:.6g} cells, {max_errors[1]:.6g} A", flush=True)


def motion_fit(u, expected, amplitude, eligible):
    import numpy as np

    good = []
    for width in WIDTHS:
        if not eligible[width]:
            continue
        fitted = selected_fit(u, expected, width)
        if (not fitted["bound"] and fitted["rms"]/amplitude <= .05
                and (fitted["ul"] - fitted["ur"])/amplitude >= .2):
            good.append(fitted)
    if not good:
        return False, 0, (np.nan, np.nan, np.nan)
    xyz = np.array([[f[k] for k in ("x", "ul", "ur")] for f in good])
    dx, dl, dr = np.ptp(xyz, axis=0)
    accepted = len(good) >= 2 and dx * len(u) <= .5 and max(dl, dr)/amplitude <= .08
    return bool(accepted), len(good), np.median(xyz, axis=0)


def check_motion(cases, calibrated):
    """Check all selected front decisions and five-frame speed decisions."""
    import numpy as np

    fields = ("case", "cfl", "arm", "index")
    motion = records(SELECTED / "all_motion.csv", fields)
    speeds = records(SELECTED / "all_speed.csv", fields)
    scope = set(cases)
    m_keys = {key for key in motion if key[:2] in scope}
    s_keys = {key for key in speeds if key[:2] in scope}
    n_motion = n_speed = 0
    max_delta = np.zeros(3)
    for case, c in cases:
        _, amplitude, _ = CASES[case]
        with np.load(HISTORY / f"case{case}_cfl{c:g}.npz", allow_pickle=False) as data:
            times, states = data["times"], data["states"]
        require(states.shape == (len(times), 6, 256), "Unexpected state history")
        for arm in ARMS:
            sequence = []
            for i, t in enumerate(times):
                gates = {w: calibrated[case, c, i, w][2] for w in WIDTHS}
                x = exact(case, t)[0]
                ok, count, (pos, left, right) = motion_fit(states[i, arm], x, amplitude, gates)
                sequence.append((ok, pos))
                key = (case, c, arm, i)
                m_keys.remove(key)
                row = motion[key]
                require(row["accepted"] == str(ok) and int(row["eligible_windows"]) == count,
                        f"Front or eligibility differs at {key}")
                if ok:
                    n_motion += 1
                    delta = [abs(pos-float(row["x"]))*256,
                             max(abs(left-float(row["ul"])), abs(right-float(row["ur"])))/amplitude]
                    max_delta[:2] = np.maximum(max_delta[:2], delta)
            for i in range(2, len(sequence)-2):
                key = (case, c, arm, i)
                s_keys.remove(key)
                row = speeds[key]
                window = sequence[i-2:i+3]
                ok = all(valid for valid, _ in window)
                require(row["accepted"] == str(ok), f"Speed acceptance differs at {key}")
                if ok:
                    n_speed += 1
                    tc = times[i-2:i+3] - times[i]
                    slope = np.polyfit(tc, [pos for _, pos in window], 1)[0]
                    change = abs(slope-float(row["speed"]))/amplitude
                    require(math.isfinite(change), f"Nonfinite speed at {key}")
                    max_delta[2] = max(max_delta[2], change)
        print(f"Selected front and speed decisions agree for case {case}, C={c:g}.", flush=True)
    require(not m_keys and not s_keys and np.isfinite(max_delta).all(), "Incomplete motion comparison")
    if len(cases) == 36:
        require((len(motion), len(speeds), n_motion, n_speed) == (4956, 4524, 4793, 3972),
                "Motion or speed counts differ")
    print(f"Accepted fronts: {n_motion}. Accepted speeds: {n_speed}.")
    print(f"Maximum accepted differences (position in cells, state/A, speed/A): {max_delta.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", action="store_true", help="Refit case 9 at C=1.6, including motion")
    mode.add_argument("--refit", action="store_true", help="Refit both complete calibration tables")
    mode.add_argument("--refit-motion", action="store_true", help="Also refit all selected fronts and speeds")
    args = parser.parse_args()
    check_histories()
    synthetic, reference = check_tables()
    if not any(vars(args).values()):
        return
    if args.example:
        cases = [(9, 1.6)]
        reference = {k: row for k, row in reference.items() if k[:2] == cases[0]}
    else:
        cases = list(itertools.product(range(len(CASES)), COURANT))
        compare_windows(dict(synthetic_windows()), synthetic, "passes")
    calibrated = dict(reference_windows(cases))
    compare_windows(calibrated, reference, "calibrated")
    if args.example or args.refit_motion:
        check_motion(cases, calibrated)


if __name__ == "__main__":
    main()
