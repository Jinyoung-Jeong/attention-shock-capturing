"""Check the rarefaction–shock diagnostics using the archived fields and measurements."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "history"
MOTION = HERE.parent / "motion" / "selected"
PARAMS = tuple(itertools.product((-.25, 0., .25), (1., 2.), (1/32, 1/16)))
SCHEDULES = (.4, .8, 1.6)
ARMS = ("identity", "uniform_all_heads", "zero_all_context",
        "fixed_initial_weights", "input_scale_0.75", "input_scale_1.25")


def require(value, name):
    if not value:
        raise ValueError(f"Check failed: {name}")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(folder, name, rows):
    if folder is not None:
        with (folder / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def reference(case, time):
    m, jump, gap = PARAMS[case]
    arrival = 2 * gap / jump
    left, right = m + jump/2, m - jump/2
    fan = .5 - gap
    if time <= arrival:
        return .5 + m*time, left, right
    front = fan + right*time + jump*np.sqrt(arrival*time)
    return front, (front - fan)/time, right


def baseline(out):
    """Tables I, IV, VI and Figure 2. Use the selected-profile extraction."""
    motion = read(MOTION / "all_motion.csv")
    speeds = read(MOTION / "all_speed.csv")
    segments = read(MOTION / "trajectory_segments_new.csv")
    windows = read(MOTION / "paired_speed_new.csv")
    expected = [(902, 916, .146, .334, .00856), (465, 476, .130, .187, .00774),
                (248, 260, .093, .180, .00930)]
    vi = [(13, 12, 315, 12, .026), (12, 12, 324, 12, .022),
          (12, 12, 153, 12, .031), (15, 12, 137, 12, .040),
          (11, 11, 54, 10, .066), (12, 11, 56, 10, .062)]
    for n, c in enumerate(SCHEDULES):
        m = [x for x in motion if float(x["cfl"]) == c and x["arm"] == "0"]
        s = [x for x in speeds if float(x["cfl"]) == c and x["arm"] == "0"]
        ok = [x for x in m if x["accepted"] == "True"]
        final = [abs(float(x["position_error"])) for x in ok if float(x["tau"]) == 2]
        residual = [abs(float(x["rh_residual"])) for x in s
                    if x["accepted"] == "True" and float(x["tau"]) >= 1.25
                    and x["crosses_arrival"] == "False"]
        stats = (len(ok), len(m), round(median(final), 3), round(max(final), 3), round(median(residual), 5))
        require(stats == expected[n], f"Table IV, C={c}: {stats}")
        print(f"IV   C={c}  accepted {len(ok)}/{len(m)}  |position| median/max {stats[2:4]}  residual {stats[4]}")
        for j, arm in enumerate(("4", "5")):
            seg = [r for r in segments if r["arm"] == arm and float(r["cfl"]) == c]
            win = [r for r in windows if r["arm"] == arm and float(r["cfl"]) == c]
            cases = {x["case"] for x in win}
            discrepancy = median(abs(float(r["discrepancy"])) for r in seg)
            stats = (len(seg), len({x["case"] for x in seg}), len(win), len(cases), round(discrepancy, 3))
            require(stats == vi[2*n+j], f"Table VI, C={c}, arm={arm}: {stats}")
            residual = median(median(abs(float(r["residual"])) for r in win if r["case"] == i) for i in cases)
            if c == 1.6:
                require(round(residual, 5) == (.01164, .01737)[j], "D.3 paired residual")
            print(f"VI   C={c}  beta={.75+.5*j}  intervals/cases {stats[:2]}  windows/cases {stats[2:4]}  gap {stats[4]}")
    panel = []
    pos = [x for x in motion if x["case"] == "9" and float(x["cfl"]) == 1.6 and x["arm"] == "0"]
    velocity = {int(x["index"]): x for x in speeds
                if x["case"] == "9" and float(x["cfl"]) == 1.6 and x["arm"] == "0"}
    require(len(pos) == 33 and len(velocity) == 29, "Figure 2 time coverage")
    for x in pos:
        t = float(x["time"])
        speed = velocity.get(int(x["index"]), {})
        front, left, right = reference(9, t)
        require(abs(front - float(x["ref_x"])) < 1e-12, "Figure 2 reference")
        valid = x["accepted"] == "True"
        panel.append(dict(time=t, tau=x["tau"], front=x["x"] if valid else "", reference_front=front,
                          left=x["ul"] if valid else "", right=x["ur"] if valid else "",
                          reference_left=left, reference_right=right,
                          speed=speed["speed"] if speed.get("accepted") == "True" else "",
                          reference_window_speed=speed.get("reference_window_speed", ""),
                          departure_cells=256*(float(x["x"])-.5-.25*t) if valid else "",
                          reference_departure_cells=256*(front-.5-.25*t)))
    save(out, "fig2_curve.csv", panel)


def wave_classes(out):
    """Figure 3a,c and Table V. Convert archived offsets to upstream-positive distances."""
    info = json.loads((HERE / "wave_classes.json").read_text(encoding="utf-8"))
    with np.load(HERE / "wave_classes.npz", allow_pickle=False) as z:
        p, u, d = z["weights"], z["mean_velocity"], z["offsets"]
        labels, target, fields = z["labels"], z["target"], z["sample"]
        require(p.shape == (512*256, 6), "wave ensemble size")
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=3e-7)
        aligned = np.where((u < 0)[:, None], p[:, ::-1], p)
        reach = -np.sign(u) * (p*d).sum(axis=1)
        np.testing.assert_array_equal(aligned, z["aligned_weights"])
        np.testing.assert_allclose(reach, z["reach"], atol=1e-7)
    entropy = -(np.clip(p, 1e-12, 1)*np.log(np.clip(p, 1e-12, 1))).sum(axis=1)
    asym = np.abs(p[:, :3].sum(axis=1) - p[:, 3:].sum(axis=1))
    profiles = []
    expected = [(56220, .242, 1.519, .545), (1420, .431, 1.455, .553), (1419, .289, 1.657, .318)]
    for i, name in enumerate(("smooth", "compressive", "expansive"), 1):
        mask = labels == i
        # Equal weight per field for the profile. Entropy and asymmetry use face means.
        hits = np.bincount(fields[mask], minlength=512)
        require(len(hits) == 512 and np.all(hits > 0), "class coverage")
        means = np.stack([np.bincount(fields[mask], weights=col[mask])/hits for col in aligned.T], axis=1)
        profile = means.mean(axis=0)
        np.testing.assert_allclose(profile, info[name]["mean_profile"], atol=1e-6)
        stats = (int(mask.sum()), round(float(profile[2]), 3), round(float(entropy[mask].mean()), 3),
                 round(float(asym[mask].mean()), 3))
        require(stats == expected[i-1], f"Table V {name}: {stats}")
        print(f"V    {name}  faces, nearest weight, entropy, asymmetry {stats}")
        profiles.extend(dict(wave=name, upstream_cells=-float(d[k]), weight=profile[k]) for k in reversed(range(6)))
    save(out, "fig3c_class_profiles.csv", profiles)
    smooth = labels == 1
    x, y = target[smooth], reach[smooth]
    corr = np.corrcoef(x, y)[0, 1]
    slope = (x @ y)/(x @ x)
    np.testing.assert_allclose([corr, slope], [.968019531369675, .952529971000902], rtol=0, atol=1e-7)
    print(f"3a   correlation {corr:.6f}  through-origin slope {slope:.6f}")
    sample = np.random.default_rng(0).choice(len(x), 2600, replace=False)
    indices = np.flatnonzero(smooth)
    save(out, "fig3a_scatter.csv", [dict(flat_face=indices[k], physical=x[k], weighted=y[k]) for k in sample])


def heads(out):
    """Figures 3b and 8. Keep each weight paired with its original candidate."""
    table = read(HERE / "heads.csv")
    require(len(table) == 864, "all head records")
    data = []
    for tau in (.5, 1., 1.5):
        faces = set()
        for j, c in enumerate(SCHEDULES):
            sel = [r for r in table if r["case"] == "9" and float(r["target_cfl"]) == c
                   and float(r["tau"]) == tau and r["source"] == "reference_state"]
            require(len(sel) == 4 and {r["head"] for r in sel} == set("0123"), "matched heads")
            face = int(sel[0]["face_index"])
            faces.update(int(x["face_index"]) for x in sel)
            w = np.mean([[float(r[f"weight_{k}"]) for k in range(6)] for r in sel], axis=0)
            with np.load(HISTORY / f"case9_cfl{c:g}.npz", allow_pickle=False) as z:
                ref = z["reference"][int(sel[0]["index"])]
            upstream = -np.sign(ref[face] + ref[face+1]) * (np.arange(6) - 2.5)
            dist = w @ upstream
            if tau == 1.5:
                require(round(float(dist), 3) == (.257, .337, .451)[j], "Fig. 3b weighted distances")
            data.extend(dict(tau=tau, target_cfl=c, lam=sel[0]["lam"], face_index=face,
                             upstream_cells=upstream[k], weight=w[k], reach=dist) for k in np.argsort(upstream))
        require(len(faces) == 1, "reference interface differs across steps")
    save(out, "fig8_matched_heads.csv", data)
    print("3b/8 matched heads at tau=1.5  reach +0.257, +0.337, +0.451 cells")


def restarts():
    """Table VII compares local RMS over A, with a separate comparison for each step."""
    data = read(HERE / "restarts.csv")
    require(len(data) == 1296, "restart records")
    errors = {(int(r["case"]), float(r["tau"]), int(r["steps"]), r["arm"]): float(r["local_rms_over_A"])
              for r in data if float(r["target_cfl"]) == 1.6 and r["state_source"] == "projected_reference"}
    require(len(errors) == 432, "restart population at target C=1.6")
    expected = [(20, 16, 0, 36, 0, 0, .03559), (28, 8, 0, 36, 0, 0, .08881),
                (0, 0, 36, 30, 6, 0, .01645), (8, 28, 0, 23, 13, 0, .00184),
                (28, 8, 0, 28, 8, 0, .00283)]
    for arm, target in zip(ARMS[1:], expected):
        counts = []
        for step in (1, 4):
            delta = np.array([errors[i,t,step,arm]-errors[i,t,step,"identity"]
                              for i in range(12) for t in (.5, 1., 1.5)])
            counts.extend(int(a.sum()) for a in (delta > 0, delta < 0, delta == 0))
        stats = (*counts, round(float(np.median(delta)), 5))
        require(stats == target, f"Table VII {arm}: {stats}")
        print(f"VII  {arm}  increase/decrease/equal at steps 1 and 4, median at step 4 {stats}")


def fields(out):
    """Table I, Figures 5f and 6. Recalculate variation in the physical window."""
    local = read(HERE / "local_oscillations.csv")
    osc = {(int(r["case"]), float(r["target_cfl"]), r["arm"], int(r["index"])): r for r in local}
    require(len(local) == len(osc) == 9912, "local profiles")
    centres = (np.arange(256) + .5)/256
    by_arm = {arm: [] for arm in ARMS[:2]}
    wave, conditions, variation = [], [], []
    checked = 0
    for i, (m, jump, gap) in enumerate(PARAMS):
        arrival = 2*gap/jump
        for c in SCHEDULES:
            name = f"case{i}_cfl{c:g}.npz"
            with np.load(HISTORY / name, allow_pickle=False) as z:
                times, ref, states = z["times"], z["reference"], z["states"]
                lam = float(z["lam"])
                np.testing.assert_allclose(states[0,0], z["initial"], atol=1e-12)
                np.testing.assert_allclose(np.diff(times), lam/256, atol=1e-14)
            require(abs(times[-1] - 2*arrival) < 1e-12, f"{name} final time")
            conditions.append(dict(file=name, case=i, m=m, jump=jump, gap=gap, arrival=arrival,
                                   target_cfl=c, lam=lam, steps=len(times)-1))
            after = {arm: [] for arm in ARMS[:2]}
            for k, t in enumerate(times):
                tau = t / arrival
                front = reference(i, t)[0]
                mask = np.abs(centres-front) < .04
                base = np.maximum(np.diff(ref[k,mask]), 0).sum()/jump
                for j, arm in enumerate(ARMS):
                    entry = osc[i,c,arm,k]
                    trace = states[k,j,mask]
                    finite = bool(np.isfinite(trace).all())
                    require(finite == (entry["finite"] == "True"), "finite mask")
                    checked += 1
                    if not finite:
                        continue
                    excess = max(0, np.maximum(np.diff(trace), 0).sum()/jump - base)
                    require(abs(excess - float(entry["upward_variation_over_A"])) < 1e-11,
                            f"{name} local variation frame {k}, arm {arm}")
                    if c == 1.6 and j < 2:
                        if tau >= 1.25:
                            after[arm].append(excess)
                        if i == 9:
                            variation.append(dict(tau=tau, arm=arm, excess_over_A=excess))
                if i == 9 and c == 1.6:
                    wave.extend(dict(frame=k, tau=tau, x=x, reference=ref[k,p], learned=states[k,0,p])
                                for p,x in enumerate(centres))
            if c == 1.6:
                for arm in after:
                    by_arm[arm].append(median(after[arm]))
    require(checked == len(osc), "coverage of variation records")
    learned, uniform = (np.array(by_arm[a]) for a in ARMS[:2])
    require(np.all(uniform > learned), "uniform-arm variation")
    np.testing.assert_allclose(np.median([learned, uniform], axis=1), [.026, .277], atol=.0005)
    save(out, "table_I_conditions.csv", conditions)
    save(out, "fig5f_variation.csv", variation)
    save(out, "fig6_profiles.csv", wave)
    print("I/5f/6  12 interactions x 3 schedules. Median excess variation at C=1.6  0.026 vs 0.277")


def wider_inputs():
    """Appendix D.5. Use constant physical dt and the same integration endpoints."""
    report = json.loads((HERE / "input_scale_audit.json").read_text(encoding="utf-8"))
    with np.load(HERE / "input_scale_rollouts.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["beta"], [1., .5, 1.5])
        fields_all, times, stopped = z["states"], z["times"], z["stopping_states"]
    with np.load(HISTORY / "case9_cfl1.6.npz", allow_pickle=False) as z:
        require(np.max(np.abs(fields_all[0,:33]-z["states"][:,0])) < 1e-12, "beta=1 repeat")
    last = np.flatnonzero(np.isfinite(fields_all[1]).all(axis=1))[-1]
    require(times[last]/.125 == .875 and np.max(np.abs(stopped[1])) > 1e6, "beta=0.5 stop")
    records = {(float(r["beta"]), int(r["index"])): r for r in read(HERE / "input_scale_motion.csv")}
    gap, velocity = [], []
    for i in range(20, 33):
        a, b = records[1.5,i], records[1.,i]
        require(a["accepted"] == b["accepted"] == "True", "D.5 common post-arrival interval")
        gap.append((float(a["x"]) - float(b["x"]))*256)
        velocity.append(sum(float(a[k])-float(b[k]) for k in ("ul","ur"))/2)
    gap = np.array(gap) - gap[0]
    v = np.array(velocity)
    integral = np.r_[0, np.cumsum((v[:-1]+v[1:])*128*np.diff(times[20:33]))]
    stats = [gap[-1], integral[-1], abs(gap[-1]-integral[-1]), max(abs(gap-integral))]
    np.testing.assert_allclose(stats, [report["results"][2][k] for k in (
        "position_shift_cells", "state_integral_cells", "endpoint_discrepancy_cells", "max_discrepancy_cells"
    )], rtol=0, atol=1e-11)
    np.testing.assert_allclose(stats, [-.223, -.497, .273, .403], rtol=0, atol=.0005)
    print("D.5  beta=0.5 last retained tau=0.875. beta=1.5 position and integral -0.223 and -0.497 cells")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write plot-ready CSVs to a new directory.")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    baseline(args.export)
    wave_classes(args.export)
    heads(args.export)
    restarts()
    fields(args.export)
    wider_inputs()


if __name__ == "__main__":
    main()
