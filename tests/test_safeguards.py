"""Checks for the interventions, run records, staged results, resumed training and data reuse."""
import inspect
import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest
import torch
import yaml

from transport_attention_fv import provenance, training
from transport_attention_fv.data import check_existing_split
from transport_attention_fv.models import build_model
from transport_attention_fv.provenance import (
    StagedOutputs,
    check_run_record,
    checkpoint_provenance,
    evaluation_label,
    require_run_identity,
    run_folder_identity,
)
from transport_attention_fv.utils import load_tensor_file, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 16, "heads": 4, "decoder_width": 16}
FROZEN = ROOT / "checkpoints" / "samples" / "burgers_1d_frozen_paper.pt"


# Interventions --------------------------------------------------------------------------

def _flux_and_weights(problem: str, model: torch.nn.Module, scale: float, intervention: str) -> dict:
    """Face fluxes and attention weights for a fixed state, per direction."""
    generator = torch.Generator().manual_seed(5)
    ratio = torch.full((2,), scale)
    if problem == "burgers_1d":
        flux, weights = model(torch.randn(2, 32, generator=generator), ratio,
                              intervention=intervention, return_attention=True)
        return {"flux": flux, "weights": weights}
    if problem == "shallow_water_1d":
        depth = 1.0 + 0.2 * torch.rand(2, 32, generator=generator)
        discharge = 0.1 * torch.randn(2, 32, generator=generator)
        flux, weights = model(torch.stack((depth, discharge), -1), ratio,
                              intervention=intervention, return_attention=True)
        return {"flux": flux, "weights": weights}
    state = torch.randn(2, 8, 8, generator=generator)
    (fx, wx), (fy, wy) = model(state, ratio, ratio, torch.tensor([1.0, 0.6]), torch.tensor([0.0, 0.8]),
                               intervention=intervention, return_attention=True)
    return {"x flux": fx, "x weights": wx, "y flux": fy, "y weights": wy}


def _time_step_dependent(problem: str, intervention: str) -> list[str]:
    """Outputs that change when the time step doubles with the state held fixed."""
    torch.manual_seed(13)
    model = build_model(problem, SMALL).eval()
    with torch.no_grad():
        small = _flux_and_weights(problem, model, 0.2, intervention)
        large = _flux_and_weights(problem, model, 0.4, intervention)
    return [name for name in small if not torch.equal(small[name], large[name])]


@pytest.mark.parametrize("problem", ["burgers_1d", "shallow_water_1d", "burgers_2d"])
def test_cfl_blind_full_removes_the_time_step_from_every_model(problem):
    names = list(_flux_and_weights(problem, build_model(problem, SMALL), 0.2, "learned"))
    assert _time_step_dependent(problem, "learned") == names
    assert _time_step_dependent(problem, "cfl_blind_full") == []


@pytest.mark.parametrize("problem", ["burgers_1d", "shallow_water_1d"])
def test_cfl_blind_already_removes_the_time_step_in_1d(problem):
    assert _time_step_dependent(problem, "cfl_blind") == []


def test_2d_cfl_blind_keeps_its_released_partial_behaviour():
    # The released 2D diagnostics used this switch; keys and values still carry the time ratio.
    assert _time_step_dependent("burgers_2d", "cfl_blind") == ["x flux", "x weights", "y flux", "y weights"]


# Labels and checkpoint identity -----------------------------------------------------------

CONFIG = {"problem": "burgers_1d", "model": {"d_model": 32, "heads": 4},
          "evaluation": {"method_label": "Learned method"}}
CONFIG_2D = {**CONFIG, "problem": "burgers_2d"}


@pytest.mark.parametrize("config, trained, evaluated, retrained, label", [
    (CONFIG, "learned", "learned", False, "Learned method"),
    (CONFIG, "learned", "cfl_blind", None, "Inference-time intervention: CFL-blind"),
    (CONFIG, "learned", "frozen_center", None, "Inference-time intervention: centre-only attention"),
    (CONFIG, "cfl_blind", "cfl_blind", True, "Retrained ablation: CFL-blind"),
    (CONFIG, "cfl_blind", "cfl_blind_full", None, "Retrained ablation: CFL-blind"),
    (CONFIG_2D, "cfl_blind", "cfl_blind_full", None,
     "Retrained ablation: CFL-blind, evaluated with CFL-blind, all inputs"),
    (CONFIG, "uniform", "learned", None, "Retrained ablation: uniform attention, evaluated with learned attention"),
    (CONFIG, None, "uniform", True, "Retrained ablation: uniform attention"),
    (CONFIG, None, "learned", False, "Learned method"),
])
def test_evaluation_labels_name_training_and_evaluation(config, trained, evaluated, retrained, label):
    assert evaluation_label(config, evaluated, trained, retrained) == label


@pytest.mark.parametrize("trained, evaluated, retrained, message", [
    ("learned", "cfl_blind", True, "is not a retrained ablation"),
    ("uniform", "learned", False, "is a retrained ablation"),
    (None, "uniform", None, "does not record"),
    (None, "learned", True, "needs its training intervention"),
])
def test_evaluation_labels_refuse_contradictions(trained, evaluated, retrained, message):
    with pytest.raises(ValueError, match=message):
        evaluation_label(CONFIG, evaluated, trained, retrained)


def test_checkpoint_provenance_refuses_another_problem_model_or_variant(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"problem": "burgers_1d", "seed": 2027, "variant": "primary", "selection": "best_large_step",
                "model_config": dict(CONFIG["model"])}, path)
    record = checkpoint_provenance(load_tensor_file(path, map_location="cpu"), CONFIG, path)
    assert record["checkpoint_seed"] == 2027 and record["training_intervention"] == "learned"
    assert record["checkpoint_sha256"] == sha256_file(path) and record["model_config_checked"]
    trained = checkpoint_provenance({"problem": "burgers_1d", "config": CONFIG,
                                     "training_intervention": "cfl_blind"}, CONFIG)
    assert trained["training_intervention"] == "cfl_blind"
    with pytest.raises(ValueError, match="model_config differs"):
        checkpoint_provenance({"model_config": {"d_model": 16, "heads": 4}}, CONFIG)
    with pytest.raises(ValueError, match="config.model differs"):
        checkpoint_provenance({"config": {**CONFIG, "model": {"d_model": 16}}}, CONFIG)
    with pytest.raises(ValueError, match="config.problem"):
        checkpoint_provenance({"config": {**CONFIG, "problem": "burgers_2d"}}, CONFIG)
    with pytest.raises(ValueError, match="burgers_2d"):
        checkpoint_provenance({"problem": "burgers_2d"}, CONFIG)
    with pytest.raises(ValueError, match="variant"):
        checkpoint_provenance({"variant": "uniform", "training_intervention": "learned"}, CONFIG)


@pytest.mark.parametrize("name, problem", [
    ("burgers_1d_seed_2027", "burgers_1d"),
    ("burgers_1d_frozen_paper", "burgers_1d"),
    ("burgers_2d_seed_2027", "burgers_2d"),
    ("shallow_water_1d_seed_2027", "shallow_water_1d"),
])
def test_released_checkpoints_match_their_production_configurations(name, problem):
    config = yaml.safe_load((ROOT / "configs" / "production" / f"{problem}.yaml").read_text(encoding="utf-8"))
    path = ROOT / "checkpoints" / "samples" / f"{name}.pt"
    record = checkpoint_provenance(load_tensor_file(path, map_location="cpu"), config, path)
    assert record["problem"] == problem
    assert record["model_config_checked"]


def test_standard_run_folders_accept_only_their_own_checkpoint(tmp_path):
    runs = tmp_path / "runs"
    evaluation = runs / "burgers_1d" / "seed_2027" / "evaluation"
    assert run_folder_identity(evaluation) == {"problem": "burgers_1d", "seed": 2027, "variant": "main"}
    assert run_folder_identity(runs / "burgers_1d" / "ablations" / "uniform" / "seed_2028" / "evaluation") == {
        "problem": "burgers_1d", "seed": 2028, "variant": "uniform"}
    assert run_folder_identity(tmp_path / "outputs" / "frozen") is None
    main = {"problem": "burgers_1d", "problem_recorded": True, "model_config_checked": True,
            "checkpoint_seed": 2027, "training_intervention": "learned"}
    require_run_identity(main, evaluation, evaluated="learned")
    for change, message in (({"checkpoint_seed": None}, "seed is None"), ({"checkpoint_seed": 2028}, "seed is 2028"),
                            ({"training_intervention": "uniform"}, "trained with 'uniform'"),
                            ({"model_config_checked": False}, "no model configuration")):
        with pytest.raises(ValueError, match=message):
            require_run_identity({**main, **change}, evaluation)
    with pytest.raises(ValueError, match="evaluation would use 'cfl_blind'"):
        require_run_identity(main, evaluation, evaluated="cfl_blind")
    require_run_identity({**main, "checkpoint_seed": None}, tmp_path / "outputs" / "frozen")


# Staged results and run records -------------------------------------------------------------

RECORD = {"problem": "burgers_1d", "checkpoint_seed": 2027, "training_intervention": "learned",
          "attention_intervention": "learned", "weights_sha256": "a" * 64, "model_config_sha256": "b" * 64}


def _publish(folder: Path, files: dict[str, str], record: dict, owned=None) -> None:
    with StagedOutputs(folder, owned or files) as stage:
        for name, text in files.items():
            (stage.path / name).write_text(text, encoding="utf-8")
        stage.record = record


def _hashes(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): sha256_file(path)
            for path in sorted(folder.rglob("*")) if path.is_file()}


def test_a_failed_stage_leaves_the_previous_result(tmp_path):
    folder = tmp_path / "burgers_1d" / "seed_2027" / "evaluation"
    _publish(folder, {"summary.csv": "first\n"}, RECORD)
    before = _hashes(folder)
    with pytest.raises(RuntimeError, match="stop"), StagedOutputs(folder, ["summary.csv"]) as stage:
        (stage.path / "summary.csv").write_text("second\n", encoding="utf-8")
        raise RuntimeError("stop")
    assert _hashes(folder) == before
    assert not list(folder.parent.glob(".evaluation.staging-*"))


def test_publication_keeps_other_commands_files_and_drops_stale_own_files(tmp_path):
    folder = tmp_path / "diagnostics"
    folder.mkdir()
    (folder / "head_interventions.csv").write_text("heads\n", encoding="utf-8")
    (folder / "reach.csv").write_text("stale\n", encoding="utf-8")
    _publish(folder, {"interventions.csv": "rows\n"}, RECORD, owned=["interventions.csv", "reach.csv"])
    assert sorted(path.name for path in folder.iterdir()) == ["head_interventions.csv", "interventions.csv",
                                                              "metadata.json"]


def test_an_interrupted_publication_is_never_taken_for_a_result(tmp_path, monkeypatch):
    folder = tmp_path / "burgers_1d" / "seed_2027" / "evaluation"
    replace, calls = provenance.os.replace, []

    def fail_on_second_file(source, target):
        calls.append(target)
        if Path(target).suffix == ".csv" and sum(Path(item).suffix == ".csv" for item in calls) == 2:
            raise OSError("interrupted")
        replace(source, target)

    monkeypatch.setattr(provenance.os, "replace", fail_on_second_file)
    with pytest.raises(OSError, match="interrupted"):
        _publish(folder, {"per_sample.csv": "a\n", "summary.csv": "b\n"}, RECORD)
    monkeypatch.setattr(provenance.os, "replace", replace)
    with pytest.raises(ValueError, match="status is 'publishing'"):
        check_run_record(folder / "summary.csv", "metadata.json", "burgers_1d", 2027, evaluated="learned")


def test_aggregation_needs_a_complete_record_that_matches_the_folder(tmp_path):
    folder = tmp_path / "burgers_1d" / "seed_2027" / "evaluation"
    summary = folder / "summary.csv"
    _publish(folder, {"summary.csv": "rows\n"}, RECORD)
    assert check_run_record(summary, "metadata.json", "burgers_1d", 2027, evaluated="learned")["status"] == "complete"
    for args, kwargs, message in (
        (("burgers_1d", 2028), {}, "checkpoint_seed is 2027"),
        (("burgers_2d", 2027), {}, "problem is 'burgers_1d'"),
        (("burgers_1d", 2027), {"variant": "uniform"}, "training_intervention is 'learned'"),
        (("burgers_1d", 2027), {"evaluated": "cfl_blind"}, "attention_intervention is 'learned'"),
    ):
        with pytest.raises(ValueError, match=message):
            check_run_record(summary, "metadata.json", *args, **kwargs)
    _publish(folder, {"summary.csv": "rows\n"}, {**RECORD, "checkpoint_seed": None})
    with pytest.raises(ValueError, match="checkpoint_seed is None"):
        check_run_record(summary, "metadata.json", "burgers_1d", 2027)
    _publish(folder, {"summary.csv": "rows\n"}, RECORD)
    summary.write_text("edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its recorded SHA-256"):
        check_run_record(summary, "metadata.json", "burgers_1d", 2027)

    legacy = tmp_path / "legacy" / "burgers_1d" / "seed_2027" / "evaluation"
    legacy.mkdir(parents=True)
    (legacy / "summary.csv").write_text("rows\n", encoding="utf-8")
    (legacy / "metadata.json").write_text(json.dumps({"attention_intervention": "learned"}), encoding="utf-8")
    with pytest.raises(ValueError, match="--allow-legacy"):
        check_run_record(legacy / "summary.csv", "metadata.json", "burgers_1d", 2027, evaluated="learned")
    assert check_run_record(legacy / "summary.csv", "metadata.json", "burgers_1d", 2027, evaluated="learned",
                            allow_legacy=True) is None
    with pytest.raises(ValueError, match="attention_intervention is 'learned'"):
        check_run_record(legacy / "summary.csv", "metadata.json", "burgers_1d", 2027, variant="uniform",
                         evaluated="uniform", allow_legacy=True)


# Scripts on the released 1D sample ----------------------------------------------------------

def _script(name: str, *arguments, patch=None) -> None:
    """Run a script's main() in this process, optionally patching names in its module."""
    main = runpy.run_path(str(ROOT / "scripts" / name), run_name=f"{Path(name).stem}_under_test")["main"]
    if patch is not None:
        patch(inspect.unwrap(main).__globals__)  # past decorators such as torch.no_grad
    argv = sys.argv
    sys.argv = [name, *map(str, arguments)]
    try:
        main()
    finally:
        sys.argv = argv


def _tiny_setup(root: Path) -> Path:
    """A one-trajectory copy of the 1D production setup in ``root``; returns its configuration."""
    config = yaml.safe_load((ROOT / "configs" / "production" / "burgers_1d.yaml").read_text(encoding="utf-8"))
    config["data"]["directory"] = str(root / "data")
    config["output"]["directory"] = str(root / "runs")
    config["evaluation"].update(timing_samples=1, timing_repeats=1)
    path = root / "burgers_1d.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    data = root / "data" / "burgers_1d" / "test.pt"
    if not data.exists():
        data.parent.mkdir(parents=True)
        sample = load_tensor_file(ROOT / "data" / "samples" / "burgers_1d.pt", map_location="cpu")
        torch.save({key: sample[key] for key in ("states", "dt_base", "parameters", "metadata")}, data)
    return path


@pytest.fixture(scope="module")
def complete_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("complete")
    config = _tiny_setup(root)
    run = root / "runs" / "burgers_1d" / "seed_2027"
    run.mkdir(parents=True)
    shutil.copy(ROOT / "checkpoints" / "samples" / "burgers_1d_seed_2027.pt", run / "checkpoint_best_large_step.pt")
    common = ("--config", config, "--seed", 2027, "--device", "cpu")
    _script("evaluate.py", *common, "--attention-only")
    _script("diagnose.py", *common)
    _script("diagnose_heads.py", *common)
    return root


@pytest.fixture
def setup(complete_run, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(complete_run, root)
    config = _tiny_setup(root)
    run = root / "runs" / "burgers_1d" / "seed_2027"
    return {"root": root, "config": config, "run": run, "diagnostics": run / "diagnostics",
            "common": ("--config", config, "--seed", 2027, "--device", "cpu")}


def test_the_released_sample_runs_end_to_end_with_complete_records(setup):
    for name in ("evaluation/metadata.json", "diagnostics/metadata.json", "diagnostics/head_metadata.json"):
        record = json.loads((setup["run"] / name).read_text(encoding="utf-8"))
        assert record["status"] == "complete" and record["checkpoint_seed"] == 2027
    out = setup["root"] / "aggregate"
    _script("aggregate.py", "--runs", setup["root"] / "runs", "--output", out)
    _script("aggregate_head_analysis.py", "--runs", setup["root"] / "runs", "--output", out)
    record = json.loads((out / "aggregate_metadata.json").read_text(encoding="utf-8"))
    assert record["unverified"] == [] and len(record["inputs"]) == 2
    assert not list(setup["root"].rglob("*.staging-*"))


def test_diagnostics_refuse_to_mix_or_replace_results(setup, tmp_path, capsys):
    before = _hashes(setup["run"])
    with pytest.raises(SystemExit):
        _script("diagnose.py", *setup["common"], "--checkpoint", FROZEN)
    assert "needs its own --output" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _script("diagnose.py", *setup["common"])
    assert "already holds" in capsys.readouterr().err
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "constant_state_consistency.csv").write_text("kept\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _script("diagnose.py", *setup["common"], "--checkpoint", FROZEN, "--output", partial)
    assert "constant_state_consistency.csv" in capsys.readouterr().err
    assert (partial / "constant_state_consistency.csv").read_text(encoding="utf-8") == "kept\n"
    with pytest.raises(ValueError, match="seed is None"):
        _script("diagnose.py", *setup["common"], "--checkpoint", FROZEN, "--output", setup["diagnostics"],
                "--overwrite")
    assert _hashes(setup["run"]) == before


def _stop_at_the_first_step(names):
    def broken(*args, **kwargs):
        raise RuntimeError("stopped at the first step")
    names["advance_model"] = broken


def _stop_after_the_first_file(names):
    write = names["_write_csv"]

    def once(path, rows):
        write(path, rows)
        raise RuntimeError("stopped after the first file")
    names["_write_csv"] = once


@pytest.mark.parametrize("patch, message", [
    (_stop_at_the_first_step, "first step"),
    (_stop_after_the_first_file, "first file"),
])
def test_a_failed_overwrite_keeps_the_previous_diagnostics(setup, patch, message):
    before = _hashes(setup["run"])
    with pytest.raises(RuntimeError, match=message):
        _script("diagnose.py", *setup["common"], "--overwrite", patch=patch)
    assert _hashes(setup["run"]) == before
    assert not list(setup["run"].glob(".diagnostics.staging-*"))
    _script("aggregate.py", "--runs", setup["root"] / "runs", "--output", setup["root"] / "aggregate")


def test_wrong_checkpoints_are_refused_before_any_result_changes(setup):
    checkpoint = setup["run"] / "checkpoint_best_large_step.pt"
    payload = load_tensor_file(checkpoint, map_location="cpu")
    before = _hashes(setup["run"])
    torch.save({**payload, "variant": "uniform"}, checkpoint)
    with pytest.raises(ValueError, match="trained with 'uniform'"):
        _script("evaluate.py", *setup["common"], "--attention-only")
    torch.save({**payload, "seed": 2028}, checkpoint)
    with pytest.raises(ValueError, match="seed is 2028"):
        _script("diagnose_heads.py", *setup["common"], "--overwrite")
    with pytest.raises(ValueError, match="seed is 2028"):
        _script("diagnose.py", *setup["common"], "--overwrite")
    torch.save(payload, checkpoint)
    after = _hashes(setup["run"])
    assert {name: digest for name, digest in after.items() if name != checkpoint.name} == {
        name: digest for name, digest in before.items() if name != checkpoint.name}


def test_aggregation_checks_every_input_before_writing(setup):
    runs, out = setup["root"] / "runs", setup["root"] / "aggregate"
    _script("aggregate.py", "--runs", runs, "--output", out)
    before = _hashes(out)
    with (setup["diagnostics"] / "interventions.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")  # the last input no longer matches its record
    with pytest.raises(ValueError, match="differs from its recorded SHA-256"):
        _script("aggregate.py", "--runs", runs, "--output", out)
    assert _hashes(out) == before


def test_one_run_must_name_the_same_weights(setup):
    runs, out = setup["root"] / "runs", setup["root"] / "aggregate"
    heads = setup["diagnostics"] / "head_metadata.json"
    record = json.loads(heads.read_text(encoding="utf-8"))
    heads.write_text(json.dumps({**record, "weights_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree on weights_sha256"):
        _script("aggregate_head_analysis.py", "--runs", runs, "--output", out)
    heads.write_text(json.dumps(record), encoding="utf-8")
    diagnostics = setup["diagnostics"] / "metadata.json"
    record = json.loads(diagnostics.read_text(encoding="utf-8"))
    diagnostics.write_text(json.dumps({**record, "weights_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree on weights_sha256"):
        _script("aggregate.py", "--runs", runs, "--output", out)


def test_results_without_records_need_allow_legacy(setup):
    runs, out = setup["root"] / "runs", setup["root"] / "aggregate"
    (setup["run"] / "evaluation" / "metadata.json").unlink()
    with pytest.raises(ValueError, match="--allow-legacy"):
        _script("aggregate.py", "--runs", runs, "--output", out)
    _script("aggregate.py", "--runs", runs, "--output", out, "--allow-legacy")
    record = json.loads((out / "aggregate_metadata.json").read_text(encoding="utf-8"))
    assert record["unverified"] == ["burgers_1d/seed_2027/evaluation/summary.csv"]


# Data -----------------------------------------------------------------------------------

def test_existing_split_must_match_its_recorded_hash(tmp_path):
    path = tmp_path / "train.pt"
    torch.save({"states": torch.zeros(2, 3, 4)}, path)
    manifest = {"splits": {"train": {"sha256": sha256_file(path)}}}
    check_existing_split(path, "train", manifest)
    with path.open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        check_existing_split(path, "train", manifest)
    with pytest.raises(RuntimeError, match="no recorded SHA-256"):
        check_existing_split(path, "validation", manifest)


def test_data_generation_checks_every_split_before_generating(tmp_path):
    config_path = _tiny_setup(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    folder = tmp_path / "data" / "burgers_1d"
    for split in ("validation", "test"):
        torch.save({"split": split}, folder / f"{split}.pt")
    manifest = {"problem": "burgers_1d", "data_config": config["data"],
                "splits": {split: {"sha256": sha256_file(folder / f"{split}.pt")} for split in ("validation", "test")}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    generated = []

    def record_generation(names):
        def generate(problem, split_config, count, seed, path, device):
            generated.append(path.name)
            torch.save({"split": path.stem}, path)
        names["generate_split"] = generate

    with (folder / "test.pt").open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)
    assert generated == [] and not (folder / "train.pt").exists()

    torch.save({"split": "test"}, folder / "test.pt")
    _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)
    assert generated == ["train.pt"]
    written = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert written["splits"]["validation"] == manifest["splits"]["validation"]
    assert written["splits"]["train"]["sha256"] == sha256_file(folder / "train.pt")

    records = _hashes(folder)
    _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)
    assert generated == ["train.pt"]
    after = _hashes(folder)
    assert after.pop("reuse_checks.jsonl") and after == records

    written["problem"] = "burgers_2d"
    (folder / "manifest.json").write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different protocol"):
        _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)


# Training -------------------------------------------------------------------------------

def _tiny_training_setup(tmp_path: Path) -> dict:
    generator = torch.Generator().manual_seed(3)
    cells = torch.arange(32) / 32
    for split, count in (("train", 8), ("validation", 4)):
        phase = 2 * torch.pi * torch.rand(count, 1, 1, generator=generator)
        amplitude = 0.5 + 0.5 * torch.rand(count, 1, 1, generator=generator)
        drift = torch.arange(9).view(1, -1, 1) / 64
        states = amplitude * torch.sin(2 * torch.pi * (cells.view(1, 1, -1) - drift) + phase)
        folder = tmp_path / "data" / "burgers_1d"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"states": states.float(), "dt_base": torch.full((count,), 0.25 / 32),
                    "parameters": {}, "metadata": {}}, folder / f"{split}.pt")
    return {
        "problem": "burgers_1d",
        "data": {"directory": str(tmp_path / "data")},
        "model": dict(SMALL),
        "training": {
            "batch_size": 4, "epochs": 3, "iterations_per_epoch": 3, "learning_rate": 1.0e-3,
            "minimum_learning_rate": 1.0e-4, "weight_decay": 0.0, "gradient_clip": 1.0,
            "gradient_weight": 1.0, "rollout_min": 1, "rollout_max": 2, "strides": [1, 2],
            "validation_stride": 2, "validation_steps": 2, "validation_interval": 1,
            "maximum_loss": 1.0e6, "deterministic": False,
        },
    }


def _train(config: dict, tmp_path: Path, folder: str) -> dict:
    output = tmp_path / folder
    training.train(config, tmp_path / "config.yaml", 7, torch.device("cpu"), output)
    return load_tensor_file(output / "checkpoint_latest.pt", map_location="cpu")


def _logged(tmp_path: Path, folder: str) -> list[dict]:
    return training._log_rows(tmp_path / folder / "training.csv")


class _Interrupted(Exception):
    pass


def _interrupt_after_first_epoch(monkeypatch, config: dict, tmp_path: Path, folder: str) -> None:
    original, calls = training.rollout_loss, {"count": 0}

    def interrupted(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] > config["training"]["iterations_per_epoch"]:
            raise _Interrupted
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "rollout_loss", interrupted)
    with pytest.raises(_Interrupted):
        _train(config, tmp_path, folder)
    monkeypatch.setattr(training, "rollout_loss", original)


def _same_weights(first: dict, second: dict) -> bool:
    return all(torch.equal(value, second["model"][name]) for name, value in first["model"].items())


def test_resumed_training_matches_an_uninterrupted_run(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    assert uninterrupted["epoch"] == 3 and "rng_state" in uninterrupted and "skipped" in uninterrupted

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "resumed")
    assert load_tensor_file(tmp_path / "resumed" / "checkpoint_latest.pt", map_location="cpu")["epoch"] == 1
    assert _same_weights(uninterrupted, _train(config, tmp_path, "resumed"))
    assert [row["epoch"] for row in _logged(tmp_path, "resumed")] == ["1", "2", "3"]

    # A crash after an epoch's log row but before its latest checkpoint repeats that epoch once.
    save = training._save_checkpoint

    def crash_before_latest_of_epoch_2(payload, path):
        if path.name == "checkpoint_latest.pt" and payload["epoch"] == 2:
            raise _Interrupted
        save(payload, path)

    monkeypatch.setattr(training, "_save_checkpoint", crash_before_latest_of_epoch_2)
    with pytest.raises(_Interrupted):
        _train(config, tmp_path, "crashed")
    monkeypatch.setattr(training, "_save_checkpoint", save)
    assert [row["epoch"] for row in _logged(tmp_path, "crashed")] == ["1", "2"]
    assert _same_weights(uninterrupted, _train(config, tmp_path, "crashed"))
    assert [row["epoch"] for row in _logged(tmp_path, "crashed")] == ["1", "2", "3"]


def test_a_checkpoint_from_earlier_code_resumes_on_a_new_sequence(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    del payload["rng_state"], payload["skipped"]
    torch.save(payload, latest)
    rows = _logged(tmp_path, "legacy")
    rows[0]["skipped"] = "5"
    training._rewrite_log(tmp_path / "legacy" / "training.csv", rows)
    legacy = _train(config, tmp_path, "legacy")
    assert not _same_weights(uninterrupted, legacy)
    assert [row["skipped"] for row in _logged(tmp_path, "legacy")] == ["5", "5", "5"]


def test_a_finished_run_needs_its_best_checkpoint(tmp_path):
    config = _tiny_training_setup(tmp_path)
    _train(config, tmp_path, "finished")
    _train(config, tmp_path, "finished")  # already complete
    (tmp_path / "finished" / "checkpoint_best_large_step.pt").unlink()
    with pytest.raises(RuntimeError, match="checkpoint_best_large_step.pt"):
        _train(config, tmp_path, "finished")
