#!/usr/bin/env python3
"""Aggregate evaluations, retrained controls and diagnostics across seeds.

Each result must sit in its standard run folder with a complete record that matches the
folder, and the evaluation and diagnostics of one run must name the same weights. Results
written before records existed are refused unless --allow-legacy is given; they are then
listed as unverified. Every input is checked before any output is written, and the outputs
are published together.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from transport_attention_fv.provenance import StagedOutputs, check_run_record, require_same_weights

RECORD = "aggregate_metadata.json"
OUTPUTS = (
    "all_seed_results.csv", "aggregate.csv",
    "all_seed_retrained_ablations.csv", "aggregate_retrained_ablations.csv",
    "all_seed_interventions.csv", "aggregate_interventions.csv",
    "reach_by_seed_and_cfl.csv", "reach_aggregate.csv",
    "attention_region_stats_by_seed.csv", "attention_region_stats_aggregate.csv",
)


def _seed(path: Path) -> int:
    return int(path.parts[-3].split("_")[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-legacy", action="store_true",
                        help="Include results written before run records existed, listed as unverified.")
    args = parser.parse_args()
    inputs, run_records, tables = [], {}, {}

    def checked(path: Path, problem: str, seed: int, variant: str = "main", evaluated: str | None = None):
        record = check_run_record(path, "metadata.json", problem, seed, variant,
                                  evaluated=evaluated, allow_legacy=args.allow_legacy)
        inputs.append({"result": path.relative_to(args.runs).as_posix(), "verified": record is not None,
                       "checkpoint_sha256": (record or {}).get("checkpoint_sha256"),
                       "weights_sha256": (record or {}).get("weights_sha256")})
        if variant == "main":
            run_records.setdefault((problem, seed), []).append(record)
        return record

    def listed(record, folder: Path, name: str) -> bool:
        if record is not None and (folder / name).exists() and name not in record["files"]:
            raise ValueError(f"{folder / name}: not among the files recorded in {folder / 'metadata.json'}")
        return (folder / name).exists()

    frames = []
    for path in sorted(args.runs.glob("*/seed_*/evaluation/summary.csv")):
        checked(path, path.parts[-4], _seed(path), evaluated="learned")
        frame = pd.read_csv(path)
        for column in ("mean_depth_conservation_error", "mean_discharge_conservation_error"):
            if column not in frame:
                frame[column] = float("nan")
        frame.insert(0, "seed", _seed(path))
        frame.insert(0, "problem", path.parts[-4])
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No evaluation summaries under {args.runs}")
    all_results = pd.concat(frames, ignore_index=True)
    tables["all_seed_results.csv"] = all_results
    group = all_results.groupby(["problem", "method", "cfl"], as_index=False)
    aggregate = group.agg(
        seeds=("seed", "count"),
        success_rate_median=("success_rate", "median"),
        success_rate_min=("success_rate", "min"),
        failures_mean=("failures", "mean"), failures_max=("failures", "max"),
        median_l1_successful=("median_l1_successful", "median"),
        median_l2_successful=("median_l2_successful", "median"),
        median_l2_successful_min=("median_l2_successful", "min"),
        median_l2_successful_max=("median_l2_successful", "max"),
        median_linf_successful=("median_linf_successful", "median"),
        sequential_steps=("sequential_steps", "first"),
        flux_evaluations=("flux_evaluations", "first"),
        timing_samples=("timing_samples", "first"),
        mean_conservation_error=("mean_conservation_error", "median"),
        mean_depth_conservation_error=("mean_depth_conservation_error", "median"),
        mean_discharge_conservation_error=("mean_discharge_conservation_error", "median"),
        wall_clock_seconds=("wall_clock_seconds", "median"),
        wall_clock_seconds_min=("wall_clock_seconds", "min"),
        wall_clock_seconds_max=("wall_clock_seconds", "max"),
        median_realized_cfl=("median_realized_cfl", "median"),
        max_realized_cfl=("max_realized_cfl", "max"),
        nonpositive_depth_count=("nonpositive_depth_count", "sum"),
        median_depth_l2=("median_depth_l2", "median"),
        median_discharge_l2=("median_discharge_l2", "median"),
    )
    tables["aggregate.csv"] = aggregate

    ablation_frames = []
    for path in sorted(args.runs.glob("*/ablations/*/seed_*/evaluation/summary.csv")):
        frame = pd.read_csv(path)
        for column in ("mean_depth_conservation_error", "mean_discharge_conservation_error"):
            if column not in frame:
                frame[column] = float("nan")
        checked(path, path.parts[-6], _seed(path), variant=path.parts[-4], evaluated=path.parts[-4])
        frame.insert(0, "seed", _seed(path))
        frame.insert(0, "variant", path.parts[-4])
        frame.insert(0, "problem", path.parts[-6])
        ablation_frames.append(frame)
    if ablation_frames:
        ablations = pd.concat(ablation_frames, ignore_index=True)
        tables["all_seed_retrained_ablations.csv"] = ablations
        tables["aggregate_retrained_ablations.csv"] = ablations.groupby(["problem", "variant", "method", "cfl"], as_index=False).agg(
            seeds=("seed", "count"),
            success_rate_median=("success_rate", "median"),
            success_rate_min=("success_rate", "min"),
            failures_mean=("failures", "mean"), failures_max=("failures", "max"),
            median_l1_successful=("median_l1_successful", "median"),
            median_l2_successful=("median_l2_successful", "median"),
            median_linf_successful=("median_linf_successful", "median"),
            sequential_steps=("sequential_steps", "first"),
            flux_evaluations=("flux_evaluations", "first"),
            timing_samples=("timing_samples", "first"),
            mean_conservation_error=("mean_conservation_error", "median"),
            mean_depth_conservation_error=("mean_depth_conservation_error", "median"),
            mean_discharge_conservation_error=("mean_discharge_conservation_error", "median"),
            wall_clock_seconds=("wall_clock_seconds", "median"),
            median_realized_cfl=("median_realized_cfl", "median"),
            max_realized_cfl=("max_realized_cfl", "max"),
            nonpositive_depth_count=("nonpositive_depth_count", "sum"),
            median_depth_l2=("median_depth_l2", "median"),
            median_discharge_l2=("median_discharge_l2", "median"),
        )
    intervention_frames = []
    reach_rows = []
    attention_region_frames = []
    for path in sorted(args.runs.glob("*/seed_*/diagnostics/interventions.csv")):
        problem, seed = path.parts[-4], _seed(path)
        record = checked(path, problem, seed)
        frame = pd.read_csv(path)
        if record is not None and set(frame["intervention"]) != set(record["interventions"]):
            raise ValueError(f"{path}: its rows {sorted(set(frame['intervention']))} are not the recorded "
                             f"interventions {sorted(record['interventions'])}")
        frame.insert(0, "seed", seed)
        frame.insert(0, "problem", problem)
        intervention_frames.append(frame)
        if listed(record, path.parent, "reach_regression_by_cfl.csv"):
            reach_frame = pd.read_csv(path.parent / "reach_regression_by_cfl.csv")
            reach_frame.insert(0, "seed", seed)
            reach_frame.insert(0, "problem", problem)
            reach_rows.extend(reach_frame.to_dict("records"))
        if listed(record, path.parent, "attention_region_stats_by_cfl.csv"):
            region_frame = pd.read_csv(path.parent / "attention_region_stats_by_cfl.csv", dtype={"head": str})
            region_frame.insert(0, "seed", seed)
            region_frame.insert(0, "problem", problem)
            attention_region_frames.append(region_frame)
    for (problem, seed), records in sorted(run_records.items()):
        require_same_weights(records, f"{args.runs / problem / f'seed_{seed}'}")
    if intervention_frames:
        interventions = pd.concat(intervention_frames, ignore_index=True)
        tables["all_seed_interventions.csv"] = interventions
        tables["aggregate_interventions.csv"] = interventions.groupby(["problem", "intervention"], as_index=False).agg(
            seeds=("seed", "count"),
            success_rate_median=("success_rate", "median"),
            success_rate_min=("success_rate", "min"),
            failures_mean=("failures", "mean"), failures_max=("failures", "max"),
            median_l2_successful=("median_l2_successful", "median"),
        )
    if reach_rows:
        reach = pd.DataFrame(reach_rows)
        tables["reach_by_seed_and_cfl.csv"] = reach
        tables["reach_aggregate.csv"] = reach.groupby(["problem", "cfl"], as_index=False).agg(
            seeds=("seed", "count"),
            slope_median=("slope", "median"), slope_min=("slope", "min"), slope_max=("slope", "max"),
            pearson_r_median=("pearson_r", "median"),
            pearson_r_min=("pearson_r", "min"), pearson_r_max=("pearson_r", "max"),
            mean_abs_transport_reach=("mean_abs_transport_reach", "median"),
            mean_abs_attention_reach=("mean_abs_attention_reach", "median"),
            max_abs_attention_reach=("max_abs_attention_reach", "max"),
            fraction_abs_attention_reach_ge_2_25=("fraction_abs_attention_reach_ge_2_25", "median"),
        )
    if attention_region_frames:
        regions = pd.concat(attention_region_frames, ignore_index=True)
        tables["attention_region_stats_by_seed.csv"] = regions
        tables["attention_region_stats_aggregate.csv"] = regions.groupby(["problem", "cfl", "region", "head"], as_index=False).agg(
            seeds=("seed", "count"),
            faces=("faces", "median"),
            attention_entropy=("attention_entropy", "median"),
            left_right_asymmetry=("left_right_asymmetry", "median"),
            upwind_bias=("upwind_bias", "median"),
            center_mass=("center_mass", "median"),
            far_mass=("far_mass", "median"),
            absolute_center_of_mass=("absolute_center_of_mass", "median"),
            upwind_center_of_mass=("upwind_center_of_mass", "median"),
        )
    unverified = [item["result"] for item in inputs if not item["verified"]]
    with StagedOutputs(args.output, OUTPUTS, record_name=RECORD) as stage:
        for name, table in tables.items():
            table.to_csv(stage.path / name, index=False)
        stage.record = {"command": "aggregate", "runs": str(args.runs.resolve()), "inputs": inputs,
                        "unverified": unverified}
    print(aggregate.to_string(index=False))
    if unverified:
        print(f"{len(unverified)} results have no run record and are unverified; see {args.output / RECORD}")


if __name__ == "__main__":
    main()
