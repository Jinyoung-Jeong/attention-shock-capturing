"""Reaggregate manuscript Appendix D.6 and G from the files beside this script. Python 3.10+ and NumPy."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np

BASE = Path(__file__).resolve().parent
COURANT = ("0.4", "0.8", "1.6")
METHODS = ("selected_profile", "two_affine")


def check(test, message):
    if not test:
        raise ValueError(message)


def load(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as inp:
        return list(csv.DictReader(inp))


def group(records, *keys):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def values(rows, column):
    return np.asarray([float(r[column]) for r in rows])


def agree(x, y, label, atol=1e-10):
    check(np.allclose(x, y, rtol=1e-11, atol=atol), label)


def verify_table(number, calculated):
    archived = json.loads((BASE / "tables.json").read_text(encoding="utf-8"))[number]["rows"]
    check(len(archived) == len(calculated), "Row count in " + number)
    for i, (target, row) in enumerate(zip(archived, calculated), 1):
        if number == "XX" and i == 1:
            # Preserve the archived display and expose the final-digit difference.
            check(target[1] == "0.015690" and row[1] == "0.015689", "Table XX deviation changed")
            print(f"Table XX Full state error: displayed {target[1]}, directly rounded {row[1]}")
            target, row = target[:1] + target[2:], row[:1] + row[2:]
        check(target == row, f"Table {number} row {i}: expected {target}, computed {row}")
    if number == "XX":
        print("Table XX: all other entries agree at displayed precision")
    else:
        print(f"Table {number}: {len(archived)} rows agree at displayed precision")


def errors(p, q):
    # Each array has two rows. The minus secant uses the unperturbed value minus the negative perturbation.
    central = np.abs((p - q).mean(axis=0)).sum() / max(np.abs(q.mean(axis=0)).sum(), 1e-12)
    side = np.abs(p - q).sum() / max(np.abs(q).sum(), 2e-12)
    return central, side


def response_profiles():
    points = load("profiles/conditions")
    probes = group(load("profiles/signed_profiles"), "condition_id", "mode")
    saved = group(load("profiles/metrics"), "condition_id", "mode")
    states = group(load("profiles/state_profiles"), "condition_id")
    weights = group(load("profiles/attention"), "condition_id")
    figure = {r["condition_id"]: r for r in load("profiles/figure_conditions")}
    check(set(figure) == {"435", "445", "1300", "1460"}, "Figure inputs")
    check(len(points) == len({x["condition_id"] for x in points}) == 312, "Response cohort")
    check(len(weights) == len(states) == 156 and len(probes) == 936, "Profile groups")
    key = ("case", "target_cfl", "index", "face_index", "epsilon_fraction")
    original = group(load("probes/influence_maps"), *key)
    d6 = group(load("probes/response_metrics"), *key)
    check(len(original) == len(d6) == 216, "D.6 records")
    fan, sine, centers = defaultdict(list), defaultdict(list), defaultdict(list)
    for pt in points:
        cid, c = pt["condition_id"], pt["cfl"]
        if cid in figure:
            for k, v in figure[cid].items():
                if k in ("dataset", "plateau"):
                    check(pt[k] == v, "Figure condition " + cid)
                else:
                    agree(float(pt[k]), float(v), "Figure metadata " + k)
        if pt["epsilon_fraction"] == "0.001":
            st = {int(r["offset"]): float(r["state"]) for r in states[cid,]}
            heads = group(weights[cid,], "head")
            check(sorted(st) == list(range(-16, 17)) and len(heads) == 4, "State and head counts")
            center = []
            for h in range(4):
                a = heads[str(h),]
                check(sorted(int(r["candidate_offset"]) for r in a) == list(range(-2, 4)), "Offsets")
                agree(values(a, "weight").sum(), 1, "Weight sum")
                agree(values(a, "normalized_gaussian").sum(), 1, "Gaussian sum")
                agree(values(a, "state"), [st[int(r["candidate_offset"])] for r in a], "Candidate states")
                center.append(-values(a, "weight") @ values(a, "position"))
            if pt["dataset"] == "sine":
                centers[c].append((float(pt["lam"]) * (st[0] + st[1]) / 2, np.mean(center)))
        pair, scores = {}, []
        for mode in ("reference", "full", "freeze_smoothness"):
            rs = sorted(probes[cid, mode], key=lambda r: int(r["offset"]))
            check([int(r["offset"]) for r in rs] == list(range(-16, 17)), "Perturbation offsets")
            p = pair[mode] = np.stack([values(rs, "plus"), values(rs, "minus")])
            agree(p.mean(axis=0), values(rs, "central"), "Central secants")
            agree((p[0] - p[1]) / 2, values(rs, "even"), "Even secants")
            if mode != "reference":
                e = errors(p, pair["reference"])
                reported, = saved[cid, mode]
                agree(e, [float(reported[k]) for k in ("central_relative_l1", "one_sided_relative_l1")], "Metrics")
                scores.append(e)
        if pt["dataset"] == "fan_shock":
            ident = (pt["case"], c, pt["index"], pt["face"], pt["epsilon_fraction"])
            archive = sorted(original.pop(ident), key=lambda r: int(r["offset"]))
            expected, = d6.pop(ident)
            check([int(r["offset"]) for r in archive] == list(range(-16, 17)), "D.6 offsets")
            p, q = [np.stack([values(archive, k + side) for side in ("_plus", "_minus")])
                    for k in ("model", "physical")]
            agree(errors(p, q), [float(expected[k]) for k in ("relative_central_l1", "relative_onesided_l1")],
                  "Original D.6 score", 2e-9)
            agree(errors(p, q), scores[0], "Original and matched D.6 score", 2e-9)
            fan[c].append(scores)
        elif float(pt["local_relative_range"]) > 0.02:
            sine[c].append(scores[0])
    check(not original and not d6, "Unmatched D.6 records")
    t18, t19 = [], []
    for c, central_passes in zip(COURANT, (4, 6, 0)):
        a, b = np.asarray(fan[c]), np.asarray(sine[c])
        check(a.shape == (72, 2, 2) and b.shape == (20, 2) and len(centers[c]) == 16, "Cohort counts")
        hits = a[:, 0, :] <= 0.25
        check(hits.sum(axis=0).tolist() == [central_passes, 0] and not hits.all(axis=1).any(), "Joint test")
        t18.append([c] + [f"{x:.3f}" for x in np.median(a, axis=0).T.flat])
        x, y = np.array(centers[c]).T
        t19.append([c, f"{np.corrcoef(x, y)[0, 1]:.4f}", f"{(x @ y)/(x @ x):.3f}"]
                   + [f"{z:.3f}" for z in np.median(b, axis=0)])
    print("D.6: 0/216 joint passes. Figures 4, 11 and 12: four input profiles checked")
    verify_table("XVIII", t18)
    verify_table("XIX", t19)


def controls():
    frames = group(load("controls/physics_front_frames"), "seed", "case", "index")
    variants = ("full", "uniform", "mlp")
    accepted = defaultdict(list)
    for (seed, case, _), data in frames.items():
        by_arm = {r["variant"]: r for r in data}
        check(set(by_arm) == set(variants) and len(data) == 3, "Control triplet")
        if all(r["accepted"] == "True" for r in data):
            errors_by_arm = []
            for arm in variants:
                row = by_arm[arm]
                state = max(abs(float(row[k]) - float(row["ref_" + k])) for k in ("ul", "ur"))
                position = abs(float(row["x"]) - float(row["ref_x"])) * float(row["n"])
                errors_by_arm.append((state / float(row["amplitude"]), position))
            accepted[seed, case].append(errors_by_arm)
    check(len(frames) == 306 and len(accepted) == 35 and sum(map(len, accepted.values())) == 247, "Coverage")
    cases = np.array([np.median(v, axis=0) for v in accepted.values()])
    t20 = []
    for k, name in enumerate(("Adjacent-state error / A", "Front-position error [cells]")):
        stats = cases[:, :, k]
        wins = " / ".join(f"{sum(stats[:, 0] < stats[:, i])}/35" for i in (1, 2))
        t20.append([name] + [f"{z:.6f}" for z in np.median(stats, axis=0)] + [wins])
    agree(np.median(cases[:, 0, 0]), 0.0156894914490718, "Full state error", 1e-14)
    verify_table("XX", t20)
    field = group(load("controls/physics_rollout_metrics"), "seed", "case", "cfl")
    check(len(field) == 108, "All seed/case/schedule triples")
    final = defaultdict(list)
    for (seed, case, c), rows in field.items():
        check(len(rows) == 3 and all(r["completed"] == "True" for r in rows), "Rollout completion")
        score = {r["variant"]: float(r["final_L1_over_A"]) for r in rows}
        check(score["full"] < min(score["uniform"], score["mlp"]), "Field error ordering")
        if c == "1.6":
            final[seed].append([score[k] for k in variants])
    check(all(len(v) == 12 for v in final.values()), "Seed coverage")
    verify_table("XXI", [[k] + [f"{z:.6f}" for z in np.median(final[k], axis=0)] for k in sorted(final)])
    repeated = group(load("repeats/regional_per_field"), "model", "region")
    t22 = []
    for model in ("Original", "2027", "2028"):
        with np.load(BASE / "repeats" / f"smooth_{model}.npz", allow_pickle=False) as data:
            ids, x, y = data["face_id"], data["target"], data["reach"]
            check(len(np.unique(ids)) == len(x) == len(y) == 56220, "Smooth face count")
            if model == "Original":
                first = (ids, x)
            else:
                agree(ids, first[0], "Smooth face IDs")
                agree(x, first[1], "Physical scales")
        groups = [repeated[model, k] for k in ("smooth", "compressive")]
        check(all(len(g) == 512 for g in groups), "Field-averaged weights")
        result = [np.corrcoef(x, y)[0, 1], (x @ y)/(x @ x)]
        result += [values(g, "nearest_upstream_weight").mean() for g in groups]
        t22.append([model] + [f"{z:.6f}" for z in result])
    verify_table("XXII", t22)


def replay_records():
    """controls/replays.csv: the archived final errors and three CPU replays of the 324 control trajectories."""
    archived = {(r["case"], r["cfl"], r["seed"], r["variant"]): r["final_L1_over_A"]
                for r in load("controls/physics_rollout_metrics")}
    rows = load("controls/replays")
    keys = [(r["case"], r["target_cfl"], r["seed"], r["variant"]) for r in rows]
    check(len(keys) == len(set(keys)) == 324 and set(keys) == set(archived), "Replays cover each trajectory once")
    check(all(r["archived"] == archived[k] for r, k in zip(rows, keys)), "Replays keep the archived errors")
    settings = ("mkl_avx512", "mkl_avx2", "mkl_compatible")
    gap = {(s, k): abs(float(r[s]) - float(r["archived"])) / float(r["archived"])
           for s in settings for r, k in zip(rows, keys)}
    for label in ("full", "uniform"):
        check(max(v for (s, k), v in gap.items() if k[3] == label) < 6e-5, f"Replays of {label}")
    above = [sum(any(gap[s, k] > 0.01 for s in settings) for k in keys if k[3] == "mlp" and k[1] == c)
             for c in COURANT]
    largest = max(v for (s, k), v in gap.items() if k[3] == "mlp")
    check(above == [34, 22, 4] and round(largest, 2) == 0.22, "Spread of the MLP replays")
    medians = [np.median([float(r[s]) for r, k in zip(rows, keys) if k[1:] == ("1.6", "2029", "mlp")])
               for s in settings]
    check([f"{m:.6f}" for m in medians] == ["0.015582", "0.015662", "0.015598"], "Seed-2029 MLP medians")
    for s in settings:
        for condition in group(rows, "case", "target_cfl", "seed").values():
            errors = {r["variant"]: float(r[s]) for r in condition}
            check(errors["full"] < min(errors["uniform"], errors["mlp"]), f"Full lowest, {s}")
    print("Replays: 324 trajectories; MLP above 1% in at least one setting 34/22/4 (largest 22%); "
          "seed-2029 MLP medians 0.015582-0.015662; Full lowest in 108/108 in each setting")


def motion(rows):
    series = sorted(rows, key=lambda row: float(row["time"]))
    check(all(r["accepted"] == "True" for r in series), "State acceptance")
    x, t = values(series, "x"), values(series, "time")
    speed = (values(series, "ul") + values(series, "ur")) / 2
    check((np.diff(t) > 0).all(), "Time order")
    integral = np.sum((speed[:-1] + speed[1:]) * 0.5 * np.diff(t))
    return x[-1] - x[0], integral, t


def fronts():
    intervals = group([r for r in load("fronts/intervals") if r["mode"] == "joint_method_longest"],
                      "cfl", "method")
    t17 = []
    for c in COURANT:
        for method, label in zip(METHODS, ("Selected profile", "Two affine")):
            cases = intervals[c, method]
            check(len(cases) == 24, "Intervention count")
            valid = [r for r in cases if r["available"] == "True"]
            d, i = values(valid, "tracked_cells"), values(valid, "integrated_cells")
            gap = np.abs(d - i)
            n, matched = len(valid), (d*i > 0).sum()
            t17.append([c, label, f"{n}/24", f"{matched}/{n}", f"{np.median(gap):.5f}",
                        f"{100*np.median(gap/np.abs(d)):.1f}"])
    verify_table("XVII", t17)
    traj = group(load("fronts/trajectories"), "nx", "cfl", "method", "beta")
    t23, t24 = [], []
    for n in ("128", "256", "512"):
        for c in COURANT[1:]:
            rs = traj[n, c, METHODS[0], "1.0"]
            rms = [np.sqrt(np.mean((values(rs, k) - values(rs, "ref_"+k))**2)) for k in ("ul", "ur", "x")]
            t23.append([n, c, f"{len(rs)}/{len(rs)}"] + [f"{v:.6g}" for v in rms])
    verify_table("XXIII", t23)
    for c in COURANT[1:]:
        for n in ("128", "256", "512"):
            for beta in ("0.75", "1.25"):
                row = [n, c, beta]
                for method in METHODS:
                    x0, i0, time0 = motion(traj[n, c, method, "1.0"])
                    x, i, time = motion(traj[n, c, method, beta])
                    agree(time, time0, "Common beta interval")
                    row.extend([f"{x-x0:.6g}", f"{i-i0:.6g}"])
                t24.append(row)
    verify_table("XXIV", t24)
    data = group([r for r in load("fronts/weno") if r["estimator"] == METHODS[0]], "cfl", "method")
    t25 = []
    for c in COURANT:
        for method, label in (("Learned", "Learned flux"), ("WENO5_SSPRK3", "WENO-5/SSP-RK3")):
            rows = sorted(data[c, method], key=lambda r: float(r["time"]))
            d, i, time = motion(rows)
            if method == "Learned":
                common = time
            else:
                agree(time, common, "Common WENO interval")
            left, right = [np.median(abs(values(rows, k)-values(rows, "ref_"+k))) for k in ("ul", "ur")]
            last = abs(float(rows[-1]["x"]) - float(rows[-1]["ref_x"])) * 256
            t25.append([c, label, f"{left:.6g} / {right:.6g}", f"{256*d:.5f} / {256*i:.5f}",
                        f"{100*abs(d-i)/abs(d):.3f}", f"{last:.5f}"])
    verify_table("XXV", t25)


def time_controls():
    absolute = [r for r in load("time/absolute_curves") if float(r["tau"]) == 2]
    check(len(absolute) == 2, "Baseline endpoints")
    check({r["method"]: (round(float(r["observed"]), 6), round(float(r["physical"]), 6))
           for r in absolute} == {"learned": (3.569040, 3.526756), "godunov": (3.228680, 3.100475)},
          "Baseline motion")
    beta = sorted((r for r in load("time/beta_curves") if float(r["tau"]) == 2), key=lambda r: r["beta"])
    observed = values(beta, "observed")
    gaps = np.abs(values(beta, "effective") - observed)
    check([f"{v:.4f}" for v in gaps] == ["0.0331", "0.0621"], "Measured law gaps")
    one = [r for r in load("time/paired_one_step_AB") if r["target"] == "continuation" and r["cfl"] == "1.6"]
    wins = sum(float(r["A_nonuniform_anchored_flux_L1"]) < float(r["B_nonuniform_anchored_flux_L1"]) for r in one)
    check((wins, len(one)) == (41, 48), "Time-input, one step")
    roll = [r for r in load("time/paired_rollout") if r["cfl"] == "1.6"]
    check(all(r["joint_completed_same_time"] == "True" for r in roll), "Rollout pairing")
    wins = [sum(float(r["A_final_L1"]) < float(r["other_final_L1"]) for r in roll
                if r["other_arm"] == arm and r["beta"] == b) for arm in "BC" for b in ("0.75", "1.25")]
    check(len(roll) == 48 and wins == [10, 12, 2, 11], "Time-input, final field")
    print("G.2: measured-law gaps 0.0331 and 0.0621 cells. A vs B: 41/48 one step, 22/24 final field")


def main():
    for rel, source in json.loads((BASE / "sources.json").read_text(encoding="utf-8")).items():
        path = (BASE / rel).resolve()
        check(path.is_relative_to(BASE) and sha256(path.read_bytes()).hexdigest() == source["sha256"], rel)
    fronts()
    time_controls()
    response_profiles()
    controls()
    replay_records()


if __name__ == "__main__":
    main()
