"""Rebuild front-motion statistics from archived fits. Run with Python 3.10+.

The selected tracks span the whole trajectory. The common-window archive
starts at normalized time 1.25 and contains both extraction methods.
"""

from collections import defaultdict
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import median, mean

HERE = Path(__file__).resolve().parent
SELECTED = HERE / "selected"
COMMON = HERE / "common"
METHODS = ("submitted_selected", "two_affine")
CFL = (.4, .8, 1.6)
ARM = {1.: 0, .75: 4, 1.25: 5}
ARMS = tuple(ARM.values())
TRIAL = ("case", "cfl", "arm")
FRAME = TRIAL + ("index",)
N = 256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def parse(k, value):
        if value == '':
            return math.nan
        if k in {'accepted','crosses_arrival','ref_calibrated','calibrated','eligible',
                 'bound','valid_input','passes','nearzero_lt_001','sign_agrees','available'}:
            return {'True':True, 'False':False}[value]
        if k in {'case','arm','index','width','frames','eligible_windows','seed'}:
            return int(value)
        if k in ('method','mode'):
            return value
        return float(value)
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [{k:parse(k,v) for k,v in row.items()} for row in csv.DictReader(f)]


def index(rows, fields):
    table = {tuple(row[k] for k in fields): row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f'Duplicate records for {fields}')
    return table


def amplitude(case):
    return (1.,2.)[(case//2)%2]


def accept(n, dx, du):
    return n>=2 and dx<=.5 and du<=.08


def aggregate_windows():
    """Rebuild late-time tracks, including rejections, from individual window fits."""
    windows = defaultdict(list)
    reference = {}
    for r in read(COMMON / "all_reference_calibration.csv"):
        key = (r["case"], r["cfl"], r["index"], r["width"])
        calibrated = (r["position_error_cells"] <= .2 and r["trace_error_over_A"] <= .04
                      and not r["bound"])
        require(key not in reference and calibrated == r["calibrated"], f"Reference {key}")
        reference[key] = calibrated
    require(len(reference) == 1896, "Unexpected selected reference coverage")
    for r in read(COMMON / "all_window_fits.csv"):
        case, c, step = r["case"], r["cfl"], r["index"]
        require(r["seed"] == -1 and r["nx"] == N and r["method"] in METHODS, "Wrong model")
        if r["method"] == METHODS[0]:
            require(reference[case, c, step, r["width"]] == r["ref_calibrated"], "Reference flag")
        key = (r["method"], case, c, ARM[r["beta"]], step)
        windows[key].append(r)
    require(len(windows) == 3792, "Unexpected number of frames")
    tracks = {method: {} for method in METHODS}
    for (method, case, c, arm, step), group in windows.items():
        require(sorted(r["width"] for r in group) == [4, 6, 8], "Missing fit width")
        a = amplitude(case)
        good = []
        for r in group:
            # The two-affine file already expresses both diagnostics in units of A.
            if method == METHODS[0]:
                rms, jump = r["rms"]/a, (r["ul"]-r["ur"])/a
            else:
                rms, jump = r["rms"], r["jump"]
            eligible = (r["valid_input"] and r["ref_calibrated"] and not r["bound"]
                        and math.isfinite(r["x"]) and rms <= .05 and jump >= .2)
            require(eligible == r["eligible"], "Window gate mismatch")
            if eligible:
                good.append(r)
        def span(k):
            vals = [r[k] for r in good]
            return max(vals)-min(vals) if vals else math.inf
        accepted = accept(len(good), N*span("x"), max(span("ul"), span("ur"))/a)
        key = (case, c, arm, step)
        row = dict(time=group[0]["time"], tau=group[0]["tau"], accepted=accepted,
                   eligible_windows=len(good))
        for k in ("x", "ul", "ur"):
            row[k] = median(r[k] for r in good) if good else math.nan
        tracks[method][key] = row

    archived = read(COMMON / "all_motion.csv")
    require(len(archived) == 3792, "Unexpected late track coverage")
    for method in METHODS:
        expected = index([dict(r, arm=ARM[r["beta"]]) for r in archived if r["method"] == method], FRAME)
        require(expected.keys() == tracks[method].keys(), "Frame keys changed")
        compare_frames(expected, tracks[method])
    return tracks


def compare_frames(expected, actual):
    for key, obs in actual.items():
        ref = expected[key]
        for k in ("accepted", "eligible_windows"):
            require(obs[k] == ref[k], f"Decision mismatch {key} {k}")
        for k in ("tau", "time", "x", "ul", "ur") if ref["accepted"] else ("tau", "time"):
            require(abs(obs[k]-ref[k]) < 1e-9, f"Measurement mismatch {key} {k}")


def speed_from_motion(motion):
    by_track = defaultdict(list)
    changed = []
    for row in sorted(motion,key=lambda v:v['index']):
        z = tuple(row[k] for k in TRIAL)
        ok = accept(row['eligible_windows'],row['x_spread'],row['trace_spread'])
        if ok != row['accepted']:
            changed.append((*z,row['index']))
        by_track[z].append(dict(row,accepted=ok))
    speeds = []
    if set(by_track) != {(k,c,b) for k in range(12) for c in CFL for b in ARMS}:
        raise ValueError('Unexpected tracks')
    for (case,c,arm),track in by_track.items():
        a = amplitude(case)
        for i in range(2,len(track)-2):
            sub = track[i-2:i+3]
            time = [x['time'] for x in sub]
            dt = [t-mean(time) for t in time]
            def slope(field):
                center = mean(r[field] for r in sub)
                return math.fsum(t*(v[field]-center) for t,v in zip(dt,sub))/math.fsum(t*t for t in dt)
            m = sub[2]
            ok = all(v['accepted'] for v in sub)
            v = slope('x') if ok else math.nan
            reference = slope('ref_x')
            residual = ((v-reference)+m['ref_speed']-(m['ul']+m['ur'])/2)/a
            speeds.append(dict(case=case,cfl=c,arm=arm,index=i,tau=m['tau'],accepted=ok,
                      speed=v,reference_window_speed=reference,rh_residual=residual,
                      crosses_arrival=sub[0]['tau']<1<sub[-1]['tau']))
    return speeds,changed


def compare(a,b,keys,fields,flags=()):
    x,y = index(a,keys),index(b,keys)
    if x.keys()!=y.keys():
        raise ValueError('Different coverage: '+str(list(x.keys()^y.keys())[:5]))
    out = dict(rows=len(x),changed={f:sum(row[f]!=y[k][f] for k,row in x.items()) for f in flags})
    for f in fields:
        err=[]
        for k, row in x.items():
            u,v=row[f],y[k][f]
            if math.isnan(u) and math.isnan(v):
                continue
            if not math.isfinite(u-v):
                raise ValueError(f'Nonfinite value: {f} at {k}')
            err.append(abs(u-v))
        out[f] = dict(pairs=len(err),max_abs=max(err))
    return out


def derive(motion, speed):
    """Re-aggregate disjoint common intervals, and separately paired speed windows."""
    track = defaultdict(list)
    for row in sorted(motion, key=lambda z:z['index']):
        track[tuple(row[k] for k in TRIAL)].append(row)
    sp = index(speed, FRAME)
    segments, estimates, rep = [], [], []
    for case in range(12):
        amp = (1.,2.)[(case//2)%2]
        for c in CFL:
            base = track[case,c,0]
            for arm in ARMS:
                q = track[case,c,arm]
                if not q or [r['index'] for r in q]!=list(range(len(base))):
                    raise ValueError('Incomplete time grid')
                if any(a['time']!=b['time'] or a['tau']!=b['tau'] for a,b in zip(q,base)):
                    raise ValueError('Unpaired schedules')
                if (case,c)==(9,1.6):
                    rep.append(dict(arm=arm,positions=sum(r['accepted'] for r in q),
                                    position_total=len(q),
                                    rejected=[(r['index'],r['tau'],r['trace_spread'])
                                              for r in q if not r['accepted']],
                                    speeds=sum(sp[case,c,arm,k]['accepted'] for k in range(2,len(q)-2)),
                                    speed_total=len(q)-4))
                if arm==0:
                    continue
                def usable(i):
                    return q[i]['tau']>=1.25 and q[i]['accepted'] and base[i]['accepted']
                def change(i):
                    return .5*((q[i]['ul']-base[i]['ul']) + (q[i]['ur']-base[i]['ur']))
                for good, block in groupby(range(len(q)),key=usable):
                    ids = list(block)
                    if not good or len(ids)<3:
                        continue
                    start, end = ids[0], ids[-1]
                    shift = lambda i: 256*(q[i]['x']-base[i]['x'])
                    integral, peak = 0., 0.
                    for i,j in zip(ids,ids[1:]):
                        integral += 128*(change(i)+change(j))*(q[j]['time']-q[i]['time'])
                        peak = max(peak, abs(shift(j)-shift(start)-integral))
                    d = shift(end)-shift(start)
                    segments.append(dict(case=case,cfl=c,arm=arm,frames=len(ids),
                        tau_start=q[start]['tau'],tau_end=q[end]['tau'],observed=d,
                        integral=integral,discrepancy=d-integral,max_discrepancy=peak))
                for i in range(2,len(q)-2):
                    a,b = sp[case,c,arm,i], sp[case,c,0,i]
                    if (a['tau']>=1.25 and a['accepted'] and b['accepted']
                            and not a['crosses_arrival']):
                        estimates.append(dict(case=case, cfl=c, arm=arm, index=i,
                            residual=(a['speed']-b['speed']-change(i))/amp))
    return {'trajectory_segments_new':segments,'paired_speed_new':estimates},rep


def pair_series(track, case, c, arm, ids):
    """Return offset, rebased displacement and integral in grid cells."""
    delta = []
    for i in ids:
        a, b = track[case, c, arm, i], track[case, c, 0, i]
        require(a["time"] == b["time"] and a["tau"] == b["tau"], "Unpaired times")
        offset = N*(a["x"]-b["x"])
        rate = N*.5*((a["ul"]-b["ul"])+(a["ur"]-b["ur"]))
        delta.append((a["time"], a["tau"], offset, rate))
    integral = 0.
    series = []
    for j, (time, tau, offset, rate) in enumerate(delta):
        if j:
            previous = delta[j-1]
            integral += .5*(rate+previous[3])*(time-previous[0])
        series.append(dict(tau=tau, offset=offset, tracked=offset-delta[0][2], integral=integral))
    return series


def joint_check(tracks):
    """Select the earliest longest contiguous run accepted by both methods."""
    main, affine = [tracks[m] for m in METHODS]
    require(main.keys() == affine.keys(), "Different method coverage")
    actual, missing, representative = [], [], {}
    for case in range(12):
        for c in CFL:
            for beta in (.75, 1.25):
                arm = ARM[beta]
                ids = sorted(i for k, g, b, i in main if (k, g, b) == (case, c, arm))
                require(ids and len(ids) == ids[-1]-ids[0]+1, "Nonconsecutive frames")
                def usable(i):
                    return all(t[case,c,b,i]["accepted"] for t in (main, affine) for b in (0, arm))
                blocks = [list(g) for ok, g in groupby(ids, key=usable) if ok]
                idx = max(blocks, key=len, default=[])
                if len(idx) < 3:
                    missing.append([case, c, beta])
                    continue
                for name, tab in tracks.items():
                    series = pair_series(tab, case, c, arm, idx)
                    dx, integ = series[-1]["tracked"], series[-1]["integral"]
                    require(math.isfinite(dx+integ) and dx != 0, "Check relative-error denominator")
                    actual.append(dict(case=case, cfl=c, beta=beta, method=name, frames=len(idx),
                        tau_start=series[0]["tau"], tau_end=series[-1]["tau"],
                        tracked_cells=dx, integrated_cells=integ, sign_agrees=dx*integ > 0,
                        endpoint_error_cells=abs(dx-integ), relative_endpoint_error=abs((dx-integ)/dx)))
                    if (case, c) == (9, 1.6):
                        representative[f"{name}_{beta}"] = dict(start=series[0], first_step=series[1],
                                                                endpoint=series[-1])
    archived = [r for r in read(COMMON / "matched_pairs.csv") if r["mode"] == "joint_method_longest"]
    keys = ("case", "cfl", "beta", "method")
    require(len(index(archived, keys)) == 144, "Expected 72 comparisons per method")
    require(missing == [[5,1.6,1.25], [7,1.6,.75]], "Different exclusions")
    checks = compare([r for r in archived if r["available"]], actual, keys,
                     ["tau_start","tau_end","tracked_cells","integrated_cells","endpoint_error_cells",
                      "relative_endpoint_error"], ["frames","sign_agrees"])
    # Table XVII displays four statistics per row, with different denominators.
    expected = [
        (24, 19, "0.02169", "125.2"), (24, 19, "0.03337", "113.2"),
        (24, 18, "0.03201", "109.7"), (24, 16, "0.03241", "112.4"),
        (22, 13, "0.06760", "95.9"),  (22, 11, "0.10403", "134.7"),
    ]
    table = []
    for c in CFL:
        for method in METHODS:
            g = [v for v in actual if v["method"] == method and v["cfl"] == c]
            n, agree = len(g), sum(v["sign_agrees"] for v in g)
            gap = median(v["endpoint_error_cells"] for v in g)
            pct = 100*median(v["relative_endpoint_error"] for v in g)
            require((n, agree, f"{gap:.5f}", f"{pct:.1f}") == expected[len(table)],
                    f"Table XVII discrepancy: {c} {method}")
            table.append(dict(cfl=c, method=method, available=n, matches=agree, median_gap_cells=gap,
                              median_relative_gap_percent=pct))
    rep = representative["submitted_selected_1.25"]
    require(round(rep["start"]["offset"], 5) == -.29760 and
            round(rep["first_step"]["offset"], 5) == -.22816 and
            round(rep["first_step"]["integral"], 6) == -.058995, "First-step lag")
    totals = {method: sum(r["matches"] for r in table if r["method"] == method) for method in METHODS}
    return dict(excluded=missing, comparisons=checks, table_XVII=table, agree_out_of_70=totals,
                representative=representative)


def validate_comparison(report, count):
    require(report["rows"] == count and not any(report["changed"].values()), "Changed decisions")
    for field, result in report.items():
        if field not in ("rows", "changed"):
            tolerance = 1e-6 if field == "relative_endpoint_error" else 1e-8
            require(result["max_abs"] <= tolerance, f"Large difference in {field}: {result}")


def main():
    motion = read(SELECTED / "all_motion.csv")
    speeds, changed = speed_from_motion(motion)
    require(not changed, f"Changed decisions: {changed[:5]}")
    require(len(motion) == 4956 and sum(x["accepted"] for x in motion) == 4793, "Motion coverage")
    require(sum(x["accepted"] for x in speeds) == 3972, "Speed coverage")
    new, rep = derive(motion, speeds)
    checks = {
        "speed": compare(read(SELECTED / "all_speed.csv"), speeds, FRAME,
                         ["tau","speed","reference_window_speed","rh_residual"],
                         ["accepted","crosses_arrival"]),
        "segments": compare(read(SELECTED / "trajectory_segments_new.csv"), new["trajectory_segments_new"],
                            TRIAL+("tau_start","tau_end"),
                            ["observed","integral","discrepancy","max_discrepancy"], ["frames"]),
        "paired": compare(read(SELECTED / "paired_speed_new.csv"), new["paired_speed_new"],
                          FRAME, ["residual"]),
    }
    for k, count in (("speed",4524), ("segments",75), ("paired",1039)):
        validate_comparison(checks[k], count)
    tracks = aggregate_windows()
    primary = index([r for r in motion if 1.25-1e-12 <= r["tau"] <= 2+1e-12], FRAME)
    require(tracks[METHODS[0]].keys() == primary.keys(), "Different time windows")
    compare_frames(primary, tracks[METHODS[0]])
    late = {method: sum(v["accepted"] for v in tracks[method].values()) for method in METHODS}
    require(list(late.values()) == [1869, 1875], "Late acceptance counts")
    joint = joint_check(tracks)
    validate_comparison(joint["comparisons"], 140)
    print(json.dumps(dict(motion_accepted=sum(r["accepted"] for r in motion), motion_rows=len(motion),
                          speed_accepted=sum(r["accepted"] for r in speeds), speed_rows=len(speeds),
                          checks=checks, accepted_out_of_1896=late,
                          representative_coverage=rep, joint=joint), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
