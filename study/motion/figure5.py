"""Verify Figure 5 panel inputs or write a new rendering to an explicit path."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = (0, 4, 5)


def records(path, field="cfl"):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if int(r["case"]) == 9 and float(r[field]) == 1.6]


def ordered(rows, arm):
    return sorted((r for r in rows if r["arm"] == str(arm)), key=lambda r: int(r["index"]))


def values(rows, field):
    return np.array([float(r[field]) for r in rows])


def panel_data(history, oscillations):
    tracks = records(HERE / "selected/all_motion.csv")
    speeds = records(HERE / "selected/all_speed.csv")
    excess = records(oscillations, "target_cfl")
    with np.load(history, allow_pickle=False) as file:
        t = file["times"]
        states = file["states"]
        ref = file["reference"]
    if states.shape != (33, 6, 256) or ref.shape != (33, 256):
        raise ValueError("Unexpected history shape for case 9")
    baseline = ordered(tracks, 0)
    tau = values(baseline, "tau")
    np.testing.assert_allclose(t / .125, tau, atol=1e-12, rtol=0)
    post = tau >= 1.25
    if post.sum() != 13:
        raise ValueError("Unexpected comparison interval")
    data = {}
    for arm in ARMS:
        track = ordered(tracks, arm)
        speed = ordered(speeds, arm)
        np.testing.assert_array_equal(values(track, "tau"), tau)
        np.testing.assert_array_equal(values(speed, "tau"), tau[2:-2])
        mean = .5*(values(track, "ul")+values(track, "ur"))
        if any(r["accepted"] != "True" for r in track if float(r["tau"]) >= 1.25):
            raise ValueError("Missing accepted trajectory at late time")
        velocity = np.array([float(r["speed"]) if r["accepted"] == "True" else np.nan for r in speed])
        data[arm] = {"mean": mean[post], "velocity": velocity}
        if arm:
            shift = 256*(values(track, "x")-values(baseline, "x"))[post]
            rate = data[arm]["mean"]-data[0]["mean"]
            integral = np.r_[0., 128*np.cumsum((rate[1:]+rate[:-1])*np.diff(t[post]))]
            data[arm].update(shift=shift-shift[0], integral=integral)
    profiles = {}
    for target in (1.5, 2.):
        i, = np.flatnonzero(tau == target)
        coords = np.arange(256)+.5-256*float(baseline[i]["ref_x"])
        cut = abs(coords) < 10
        profiles[target] = (coords[cut], states[i, 0, cut], states[i, 1, cut], ref[i, cut])
    variation = []
    for label in ("identity", "uniform_all_heads"):
        group = ordered(excess, label)
        np.testing.assert_allclose(values(group, "tau"), tau, atol=1e-12, rtol=0)
        variation.append(values(group, "upward_variation_over_A"))
    observed = [data[a][k][-1] for a in (4, 5) for k in ("shift", "integral")]
    np.testing.assert_allclose(observed, [.19068, .23368, -.16720, -.22303], atol=5e-6, rtol=0)
    return dict(tau=tau, post=post, data=data, profiles=profiles, variation=variation,
                ref_mean=values(baseline, "ref_speed")[post],
                ref_speed=values(ordered(speeds, 0), "reference_window_speed"))


def draw(packet, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tau, post, data = packet["tau"], packet["post"], packet["data"]
    fig, grid = plt.subplots(3, 2, figsize=(10, 8.8), layout="constrained")
    a, d, b, e, c, f = grid.flat
    colors = ("#0072B2", "#009E73", "#995090")
    names = ("Unmodified", "Input ratio × 0.75", "Input ratio × 1.25")
    ts = tau[2:-2]
    valid = ts >= 1.25
    for arm, color, name in zip(ARMS, colors, names):
        a.plot(tau[post], data[arm]["mean"], color=color, label=name)
        b.plot(ts[valid], data[arm]["velocity"][valid], color=color)
        if arm:
            c.plot(tau[post], data[arm]["shift"], color=color)
            c.plot(tau[post], data[arm]["integral"], ls="--", color=color)
    a.plot(tau[post], packet["ref_mean"], "k--", label="Reference")
    b.plot(ts[valid], packet["ref_speed"][valid], "k--")
    a.legend(fontsize=8, ncol=2)
    c.axhline(0, color="0.65", lw=.7)
    c.text(.03, .97, "Solid: tracked\nDashed: integrated", transform=c.transAxes, va="top", fontsize=8)
    for ax in (a, b, c):
        ax.set(xlim=(1.25, 2), xticks=[1.25, 1.5, 1.75, 2])
    for ax, target in ((d, 1.5), (e, 2.)):
        x, u, uniform, exact = packet["profiles"][target]
        ax.plot(x, u, color=colors[0], label=names[0])
        ax.plot(x, uniform, color="#D55E00", label="Uniform weights")
        ax.plot(x, exact, "k--", label="Reference")
        ax.set(xlim=(-10,10), xlabel=r"$(x-x_{s,\mathrm{ref}})/\Delta x$")
    d.legend(fontsize=8)
    f.plot(tau, packet["variation"][0], color=colors[0], label=names[0])
    f.plot(tau, packet["variation"][1], color="#D55E00", label="Uniform weights")
    f.legend(fontsize=8)
    f.axvline(1., ls=":", color="0.4")
    f.set(xlim=(0,2))
    for ax in (c,f):
        ax.set_xlabel(r"Time $t/t_a$")
    for ax, title, ylabel in (
        (a, "(a) Adjacent-state average", r"$(u_L+u_R)/2$"),
        (b, "(b) Front speed from position", "Front speed"),
        (c, "(c) Additional trajectory separation", "Displacement (cells)"),
        (d, "(d) Shock profile at $t/t_a=1.5$", "Velocity"),
        (e, "(e) Shock profile at $t/t_a=2$", "Velocity"),
        (f, "(f) Excess upward variation", "Variation / initial jump"),
    ):
        ax.set_title(title, loc="left", size=11)
        ax.set_ylabel(ylabel)
        ax.spines[["right", "top"]].set_visible(False)
    with destination.open("xb") as out:
        fig.savefig(out, format="png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New PNG file. Existing files are protected.")
    args = parser.parse_args()
    panels = panel_data(HERE.parent / "history/case9_cfl1.6.npz",
                        HERE.parent / "transport/local_oscillations.csv")
    if args.output:
        if args.output.suffix.lower() != ".png":
            parser.error("Use a .png extension")
        draw(panels, args.output)
    print(json.dumps({"frames": len(panels["tau"]), "common_frames": int(panels["post"].sum()),
                      "panels": 6, "output": str(args.output) if args.output else None}))
