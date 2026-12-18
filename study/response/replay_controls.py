"""Roll the nine trained controls of Tables XX–XXI out again from the released checkpoint archive.

The archive is `reported_checkpoints.zip` of release v0.1.0 (docs/RELEASE_ASSETS.md); it is read
directly, without extraction. Each of the 324 trajectories (12 interactions x three target Courant
numbers x three seeds x three architectures) is advanced in float64 on one CPU thread, and its final
L1 error over A is compared with the archived value in controls/physics_rollout_metrics.csv.
Ordered-stencil MLP rollouts amplify rounding differences, so their errors depend on the CPU and the
math library; see the response guide.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE.parent / "history"))
from check_history import reference, schedule

from transport_attention_fv.models import build_model
from transport_attention_fv.numerics import conservative_update_1d

ARCHIVE_SHA256 = "0a740e7af90dbb88a8d151c5df3878df67d3c7f14d276c1295eda97c7381746d"
FOLDERS = {"full": "runs/burgers_1d", "uniform": "runs/burgers_1d/ablations/uniform",
           "mlp": "control_runs/burgers_1d"}
VARIANTS = {"full": "primary", "uniform": "uniform", "mlp": "ordered_stencil_mlp"}


def load_models(archive: Path) -> dict:
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        sys.exit(f"{archive} is not the released reported_checkpoints.zip (SHA-256 differs).")
    models = {}
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        for (label, folder), seed in ((item, seed) for item in FOLDERS.items() for seed in (2027, 2028, 2029)):
            name = f"artifacts/production/{folder}/seed_{seed}/checkpoint_best_large_step.pt"
            saved = torch.load(io.BytesIO(bundle.read(name)), map_location="cpu", weights_only=True)
            if (saved["seed"], saved["selection"], saved["variant"]) != (seed, "best_large_step", VARIANTS[label]):
                sys.exit(f"Unexpected checkpoint {name}")
            model = build_model(saved["problem"], saved["model_config"]).double().eval()
            model.load_state_dict(saved["model"], strict=True)
            models[label, seed] = model
    return models


@torch.inference_mode()
def final_error(row: dict, model, nudge: bool = False) -> float:
    """Final L1/A of one archived trajectory; `nudge` raises cell 127 by one ulp after the first update."""
    case, target = int(row["case"]), float(row["cfl"])
    initial, times, lam = schedule(case, target)
    if len(times) - 1 != int(row["requested_steps"]) or abs(lam - float(row["lambda_value"])) > 1e-14:
        sys.exit(f"Schedule differs from the archive: case {case}, target {target}")
    exact = reference(initial, times)[-1]
    state = torch.from_numpy(initial).unsqueeze(0)
    intervention = "uniform" if row["variant"] == "uniform" else "learned"
    for step in range(1, len(times)):
        state = conservative_update_1d(state, model(state, lam, intervention=intervention), lam)
        if nudge and step == 1:
            state[0, 127] = torch.nextafter(state[0, 127], state.new_tensor(float("inf")))
    if not torch.isfinite(state).all():
        sys.exit(f"Non-finite state: {row['variant']} {row['seed']}, case {case}, target {target}")
    return float(np.mean(np.abs(state.numpy()[0] - exact)) / float(row["amplitude"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", required=True, type=Path, help="path of reported_checkpoints.zip")
    parser.add_argument("--output", type=Path, help="write every trajectory's archived and replayed error to this new CSV")
    args = parser.parse_args()
    if args.output is not None:  # checked before the replay, so no file is ever replaced
        if args.output.resolve() == args.archive.resolve():
            sys.exit(f"--output {args.output} is the input archive; choose a new file.")
        if args.output.exists():
            sys.exit(f"{args.output} already exists; choose a new file.")
    torch.set_num_threads(1)
    models = load_models(args.archive)
    with (HERE / "controls/physics_rollout_metrics.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    results = {}
    for row in rows:
        key = int(row["case"]), row["cfl"], int(row["seed"]), row["variant"]
        results[key] = float(row["final_L1_over_A"]), final_error(row, models[row["variant"], int(row["seed"])])
    if len(results) != 324:
        sys.exit(f"Expected 324 trajectories, found {len(results)}")
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, "
          f"CPU capability {torch.backends.cpu.get_cpu_capability()}, MKL_CBWR={os.environ.get('MKL_CBWR', 'unset')}, "
          "one thread, float64")
    for label in ("full", "uniform", "mlp"):
        gaps = {key: abs(replayed - archived) / archived
                for key, (archived, replayed) in results.items() if key[3] == label}
        above = [sum(gap > 0.01 for key, gap in gaps.items() if key[1] == target) for target in ("0.4", "0.8", "1.6")]
        print(f"{label:8s} largest relative difference {max(gaps.values()):.2e}; "
              f"above 1% at targets 0.4/0.8/1.6: {above[0]}/{above[1]}/{above[2]} of 36 each")
    print("Table XXI, target 1.6, median over the 12 interactions (archived / replayed):")
    for seed in (2027, 2028, 2029):
        cells = []
        for label in ("full", "uniform", "mlp"):
            pairs = [results[case, "1.6", seed, label] for case in range(12)]
            cells.append(f"{label} {statistics.median(a for a, _ in pairs):.6f} / {statistics.median(r for _, r in pairs):.6f}")
        print(f"  seed {seed}: " + "; ".join(cells))
    conditions = {key[:3] for key in results}
    lowest = sum(results[c + ("full",)][1] < min(results[c + ("uniform",)][1], results[c + ("mlp",)][1]) for c in conditions)
    print(f"Full lower than both trained controls (replayed): {lowest}/{len(conditions)} conditions")
    row = next(r for r in rows if (r["case"], r["cfl"], r["seed"], r["variant"]) == ("1", "1.6", "2028", "mlp"))
    model = models["mlp", 2028]
    print(f"Case 1, target 1.6, MLP seed 2028: {final_error(row, model):.6f}; "
          f"one ulp higher in cell 127 after the first update: {final_error(row, model, nudge=True):.6f}")
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as handle:  # never replaces a file
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["case", "target_cfl", "seed", "variant", "archived", "replayed"])
            for key, (archived, replayed) in sorted(results.items()):
                writer.writerow([*key, repr(archived), repr(replayed)])
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
