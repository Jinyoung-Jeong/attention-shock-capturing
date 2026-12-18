"""Recompute reported benchmark quantities from saved outputs. No model imports."""
import csv
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
CFL = ("0.4", "0.8", "1.6")
close = np.testing.assert_allclose


def table(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def column(records, name):
    return np.array([float(row[name]) for row in records])


def canonical():
    defects = []
    for row in table("constant_state_consistency"):
        u, lam = float(row["state"]), float(row["cfl"])
        err = abs(float(row["predicted_flux_mean"]) - float(row["gauge_offset_from_zero_state"]) - u*u/2)
        close(err, float(row["gauge_corrected_consistency_error"]), atol=3e-7)
        defects.append((err, abs(lam*u)))
    close(max(d for d, c in defects), .02247, atol=5e-6)
    close(max(d for d, c in defects if c <= 1.6), .0083, atol=5e-5)
    shock = table("riemann_shock_speed")
    sonic = table("sonic_rarefaction")
    speed = column([r for r in shock if float(r["time"]) == .125], "measured_speed")
    check(len(speed) == 6 and max(abs(2*speed-1)) < .015, "Shock speed")
    check(all(r["finite"] == "True" for r in sonic + shock), "Nonfinite canonical case")
    core = column(sonic, "central_l2")
    close([core.min(), core.max()], [.0109, .0244], atol=5e-5)
    mass = np.r_[column(shock,"mass_error") / column(shock,"nx"), column(sonic,"mass_error") / 256]
    check(max(abs(mass)) <= 6e-8, "Integrated mass")
    print("III: constant flux, shock speed, sonic rarefaction and integrated mass checked")


def draw(seed):
    # Reconstruct the CPU generator from its random words without a tensor library.
    rng = np.random.RandomState(seed)
    w = rng.randint(0, 2**32, 37, dtype=np.uint64)
    n = int(w[0]) % 5 + 2
    bits = (w[1:1+6*n:2] << 32) | w[2:1+6*n:2]
    center, width, amp = ((bits & ((1 << 53)-1)).astype(float)/(1 << 53)).reshape(3,n,1)
    width = .05 + .2*width
    x = np.arange(256)[None,:]/256
    return ((3*amp-1.5) * ((x >= center-width/2) & (x < center+width/2))).sum(0)


def ensemble():
    precision = table("ensemble_precision")
    scores = table("ensemble_L1_per_sample")
    check(len(precision) == len(scores) == 2304, "Ensemble coverage")
    with np.load(BASE/"ensemble_L1_original_fields.npz", allow_pickle=False) as z:
        u, truth = z["initial"], z["reference"]
        ids = z["accepted_seeds"]
        generated = [(seed, draw(seed)) for seed in range(42, int(ids[-1])+1)]
        accepted = [(seed, v) for seed, v in generated if max(abs(v)) >= .3]
        np.testing.assert_array_equal(ids, [seed for seed, v in accepted])
        np.testing.assert_array_equal(u, [v for seed, v in accepted])
        close(z["terminal_time"], 32 / (256*np.max(abs(u),axis=1)), atol=1e-14)
        check(ids[141] == 185, "Failure index")
        count = []
        for i, c in enumerate(z["target_C"]):
            for j, method in enumerate(z["methods"]):
                a = sorted([r for r in precision if r["requested_cfl"] == str(c) and r["method"] == method],
                           key=lambda r:int(r["sample"]))
                b = sorted([r for r in scores if r["target_C"] == str(c) and r["method"] == method],
                           key=lambda r:int(r["sample"]))
                np.testing.assert_array_equal(column(b,"accepted_seed"), ids)
                for records in (a,b):
                    np.testing.assert_array_equal(column(records,"sample"), np.arange(256))
                    close(column(records,"terminal_time"), z["terminal_time"], atol=1e-14)
                    close(column(records,"steps"), 32/c)
                final = z["final"][i,j]
                finite = np.isfinite(final).all(axis=1)
                diff = final[finite] - truth[finite]
                l1 = abs(diff).mean(axis=1)
                l2 = np.sqrt((diff**2).mean(axis=1))
                passed = finite.copy()
                passed[finite] = l2 < 1
                for records, fkey, skey in [(a,"finite","success"),(b,"finite_completion","passes_original_L2_criterion")]:
                    np.testing.assert_array_equal(finite, [r[fkey]=="True" for r in records])
                    np.testing.assert_array_equal(passed, [r[skey]=="True" for r in records])
                close(l2, column([r for r in a if r["finite"]=="True"],"l2"), atol=1e-12)
                close(l1, column([r for r in b if r["finite_completion"]=="True"],"L1"), atol=1e-12)
                # Preserve the original reduction order for mass near machine precision.
                mass = np.median(column([r for r in a if r["success"]=="True"],"mass_error"))
                count.append((sum(finite),sum(passed)))
                print(f"VIII/XIV {c:g} {method}: {sum(finite)} finite, {sum(passed)} passed, "
                      f"L2 {np.median(l2):.5f}, mass {mass:.2e}, L1 median {np.median(l1):.7f}, mean {l1.mean():.7f}")
        check(count==[(256,256)]*4+[(251,247),(256,256),(255,255),(12,9),(256,256)], "Completion counts")


def sine_mean(n,t):
    edge = np.arange(n+1)/n
    lo, hi = edge-1.5*t, edge-.5*t
    for _ in range(65):
        xi = (lo+hi)/2
        a = xi + t*(1+.5*np.sin(2*np.pi*xi)) < edge
        lo,hi = np.where(a,xi,lo), np.where(a,hi,xi)
    xi = (lo+hi)/2
    u = 1+.5*np.sin(2*np.pi*xi)
    return n*np.diff(xi - .5*np.cos(2*np.pi*xi)/(2*np.pi) + t*u*u/2)


def refinement():
    with np.load(BASE/"sine_final.npz",allow_pickle=False) as z:
        data = table("sine_sensitivity")
        check(len(data)==15,"Sine coverage")
        for r in data:
            n, steps = int(r["nx"]),int(r["steps"])
            error = z[r["array"]] - sine_mean(n,.15)
            l2 = np.sqrt(np.mean(error**2))
            close(l2,float(r["l2"]),atol=3e-13)
            if steps != 4608:
                print(f"IX {n} cells, {steps} updates: {l2:.6f}")
        previous = None
        for n in (32,64,128,256,512):
            group = {r["method"]:float(r["l2"]) for r in data if int(r["nx"])==n and int(r["steps"])==4608}
            learned, weno = group["attention"], group["weno5_ssprk3"]
            order = "-" if previous is None else f"{np.log2(previous/weno):.2f}"
            previous = weno
            print(f"X {n} cells: {learned:.3e}, {weno:.3e}, order {order}")
    with np.load(BASE/"refinement_fields.npz",allow_pickle=False) as z:
        for r in table("fixed_cfl_refinement"):
            n = int(r["n"])
            key = f"refine_{r['kind']}_n{n}_c{r['cfl']}_"
            err = abs(z[key+"final"]-z[key+"reference"])
            close(err.mean(),float(r["L1"]),atol=1e-13)
            if r["kind"]=="shock":
                close(err[n//4:3*n//4].sum()/n,float(r["shock_window_L1"]),atol=1e-13)
    with np.load(BASE/"graded_grids.npz",allow_pickle=False) as z:
        for row in table("geometry_all_refinements"):
            for n in (128,256,512):
                key = f"case{row['case']}_n{n}_r{row['width_ratio']}_c{row['cfl']}_"
                widths = np.diff(z[key+"edges"])
                close(widths.sum(),1)
                check(min(widths)>0,"Cell ordering")
                close(widths @ abs(z[key+"states"]-z[key+"reference"]),float(row[f"L1_{n}"]),atol=1e-13)
    print("XII and XVI: fixed-C errors and volume-weighted mesh errors checked")


def stability():
    data = table("amplification_summary")
    curves = table("amplification_curves")
    with np.load(BASE/"linearized_update.npz",allow_pickle=False) as z:
        freq = np.exp(1j*np.outer(z["locations"], z["theta"]))
        g = z["jacobian"] @ freq
        check(g.shape == (292,1025),"Fourier sweep dimensions")
        peak = abs(g).max(axis=1)
        close(peak,column(data,"max_amplification"),atol=1e-13)
        close(z["u"],column(data,"u"))
        close(z["lam"],column(data,"lambda_value"))
        close(abs(g[:,::8]).ravel(),column(curves,"abs_G"),atol=1e-13)
        local = (abs(z["u"])<=1.25) & (z["lam"]<=3.2+1.e-12)
        envelope = (abs(z["u"])>=.3) & (z["lam"]<=1.6/.3)
        for mask,n,k,target in [(local,40,15,1.003829),(envelope,280,161,1.839180)]:
            check(mask.sum()==n and (peak[mask]>1+1e-10).sum()==k,"Amplification counts")
            close(peak[mask].max(),target,atol=5e-7,rtol=0)
    speeds = table("constant_effective_speed")
    close(column(speeds,"update_effective_speed")-column(speeds,"physical_speed"),
          column(speeds,"error"),atol=1e-13)
    print("II and Figure 9: 15/40 interaction and 161/280 envelope settings amplify")


def variation():
    roll = table("interaction_entropy_timeseries")
    stats = table("interaction_entropy_summary")
    ens = table("ensemble_entropy_summary")
    for c, expected in zip(CFL,(0,1,4)):
        group = [r for r in stats if r["cfl"]==c]
        check(len(group)==12,"Interaction count")
        for row in group:
            h = [r for r in roll if r["case"]==row["case"] and r["cfl"]==c]
            tv,low,high,energy = [column(h,key) for key in ("TV","minimum","maximum","entropy")]
            close([max(tv)/tv[0],max(high)-high[0],low[0]-min(low)],
                  [float(row[k]) for k in ("max_TV_ratio","max_overshoot","max_undershoot")],atol=1e-13)
            check(max(np.diff(energy)) <= 1e-12*max(1,energy[0]),"Interaction energy")
        fields = [r for r in ens if r["cfl"]==c]
        check(len(fields)==256 and sum(int(r["positive_entropy_steps"])>0 for r in fields)==expected,
              "Ensemble energy")
        print(f"XIII {c}: {max(column(group,'max_TV_ratio')):.4f} "
              f"{max(column(group,'max_overshoot')):.5f} {max(column(group,'max_undershoot')):.5f} "
              f"energy increases 0/12, {expected}/256")
    failed = table("failed_trajectory")
    check(len(failed)==18 and all(r["sample"]=="141" and r["cfl"]=="1.6" for r in failed),"Fig. 10d")


def timings():
    gpu = table("gpu_repeats")
    for c in ("0.4","1.6"):
        for method in ("WENO5_ssprk3","paper_frozen"):
            r = [x for x in gpu if x["target_cfl"]==c and x["model"]==method]
            check(len(r)==15 and all(x["timed_result_finite"]=="True" for x in r),"GPU repeats")
            stats = np.percentile(column(r,"seconds"),[50,10,90])
            close(stats,[float(r[0][k]) for k in ("median_seconds","p10_seconds","p90_seconds")])
            print(f"XI {c} {method}, batch 8 median, p10, p90 ms:",np.round(stats*1000,2))
    runs = table("accuracy_cost")
    costs = table("timing_repeats")
    for c in CFL:
        for method in ("LTS_Godunov","Learned","WENO5_SSPRK3"):
            r = [x for x in runs if x["method"]==method and x["target_C"]==c]
            check(len(r)==12,"CPU conditions")
            for case in r:
                repeats = [x for x in costs if all(x[k]==case[k] for k in ("case","target_C","method"))]
                check(len(repeats)==5,"CPU repeats")
                for field in ("seconds","seconds_per_step"):
                    close(np.median(column(repeats,field)),float(case[field+"_median"]))
            normalized = column(r,"final_L1") / column(r,"A")
            close(normalized,column(r,"final_L1_over_A"),atol=1e-13)
            print(f"XV {c} {method}: L1/A {np.median(normalized):.7f}, "
                  f"rollout {1000*np.median(column(r,'seconds_median')):.3f} ms, "
                  f"step {1000*np.median(column(r,'seconds_per_step_median')):.4f} ms")


if __name__ == "__main__":
    canonical()
    ensemble()
    refinement()
    stability()
    variation()
    timings()
    print("Benchmark checks passed.")
