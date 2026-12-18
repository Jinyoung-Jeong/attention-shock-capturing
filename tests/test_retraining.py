"""Safeguards of the retraining path: data hashes, resumable training and evaluation labels."""
import inspect
import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest
import torch
import yaml

from transport_attention_fv import evaluation, training
from transport_attention_fv.data import check_existing_split
from transport_attention_fv.evaluation import (
    checkpoint_selection,
    evaluate,
    method_label,
    training_intervention,
)
from transport_attention_fv.utils import load_tensor_file, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 16, "heads": 4, "decoder_width": 16}


def _hashes(folder: Path) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in sorted(folder.iterdir()) if path.is_file()}


# Data -------------------------------------------------------------------------------------

def _script(name: str, *arguments, patch=None) -> None:
    """Run a script's main() in this process, optionally replacing names in its module."""
    main = runpy.run_path(str(ROOT / "scripts" / name), run_name=f"{Path(name).stem}_under_test")["main"]
    if patch is not None:
        patch(inspect.unwrap(main).__globals__)
    argv = sys.argv
    sys.argv = [name, *map(str, arguments)]
    try:
        main()
    finally:
        sys.argv = argv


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
    config = yaml.safe_load((ROOT / "configs/production/burgers_1d.yaml").read_text(encoding="utf-8"))
    config["data"]["directory"] = str(tmp_path / "data")
    config_path = tmp_path / "burgers_1d.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    folder = tmp_path / "data" / "burgers_1d"
    folder.mkdir(parents=True)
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

    run = ("generate_data.py", "--config", config_path, "--device", "cpu")
    with (folder / "test.pt").open("ab") as handle:  # a damaged split stops the run before anything is written
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        _script(*run, patch=record_generation)
    assert generated == [] and not (folder / "train.pt").exists()

    torch.save({"split": "test"}, folder / "test.pt")
    _script(*run, patch=record_generation)
    assert generated == ["train.pt"]
    written = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert written["splits"]["validation"] == manifest["splits"]["validation"]
    assert written["splits"]["train"]["sha256"] == sha256_file(folder / "train.pt")
    assert written["config"] == config_path.as_posix()  # recorded as given, not resolved

    before = _hashes(folder)  # complete, matching data: nothing is generated or rewritten
    _script(*run, patch=record_generation)
    assert generated == ["train.pt"] and _hashes(folder) == before

    written["problem"] = "burgers_2d"
    (folder / "manifest.json").write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different protocol"):
        _script(*run, patch=record_generation)


def test_data_generation_reuses_data_that_were_only_moved(tmp_path):
    config = yaml.safe_load((ROOT / "configs/production/burgers_1d.yaml").read_text(encoding="utf-8"))
    config["data"]["directory"] = str(tmp_path / "data")
    config_path = tmp_path / "burgers_1d.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    generated = []

    def record_generation(names):
        def generate(problem, split_config, count, seed, path, device):
            generated.append(path.name)
            torch.save({"split": path.stem}, path)
        names["generate_split"] = generate

    _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)
    assert generated == ["train.pt", "validation.pt", "test.pt"]
    shutil.move(tmp_path / "data", tmp_path / "moved")
    config["data"]["directory"] = str(tmp_path / "moved")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    before = _hashes(tmp_path / "moved" / "burgers_1d")
    _script("generate_data.py", "--config", config_path, "--device", "cpu", patch=record_generation)
    assert len(generated) == 3 and _hashes(tmp_path / "moved" / "burgers_1d") == before


# Training ---------------------------------------------------------------------------------

def _write_data(folder: Path, seed: int = 3) -> None:
    """Small 1D trajectories and their manifest, as scripts/generate_data.py records them."""
    generator = torch.Generator().manual_seed(seed)
    cells = torch.arange(32) / 32
    folder.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 8), ("validation", 4)):
        phase = 2 * torch.pi * torch.rand(count, 1, 1, generator=generator)
        amplitude = 0.5 + 0.5 * torch.rand(count, 1, 1, generator=generator)
        drift = torch.arange(9).view(1, -1, 1) / 64
        states = amplitude * torch.sin(2 * torch.pi * (cells.view(1, 1, -1) - drift) + phase)
        torch.save({"states": states.float(), "dt_base": torch.full((count,), 0.25 / 32),
                    "parameters": {}, "metadata": {}}, folder / f"{split}.pt")
    manifest = {"problem": "burgers_1d", "data_config": {},
                "splits": {split: {"sha256": sha256_file(folder / f"{split}.pt")} for split in ("train", "validation")}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _tiny_training_setup(tmp_path: Path) -> dict:
    _write_data(tmp_path / "data" / "burgers_1d")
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


def _logged(tmp_path: Path, folder: str) -> list[str]:
    return [row["epoch"] for row in training._log_rows(tmp_path / folder / "training.csv")]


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


def _crash_on_saving_latest(monkeypatch, epoch: int, after: bool) -> None:
    """Interrupt a run when the latest checkpoint of an epoch is saved, before or after the file is written."""
    save = training._save_checkpoint

    def crash(payload, path):
        if path.name == "checkpoint_latest.pt" and payload["epoch"] == epoch:
            if after:
                save(payload, path)
            raise _Interrupted
        save(payload, path)

    monkeypatch.setattr(training, "_save_checkpoint", crash)


def _best(tmp_path: Path, folder: str) -> dict:
    return load_tensor_file(tmp_path / folder / "checkpoint_best_large_step.pt", map_location="cpu")


def test_resumed_training_matches_an_uninterrupted_run(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    assert uninterrupted["epoch"] == 3 and "rng_state" in uninterrupted and "skipped" in uninterrupted
    best = _best(tmp_path, "uninterrupted")
    assert best["selection"] == "best_large_step"
    record = uninterrupted["best_checkpoints"]["best_large_step"]
    assert record["epoch"] == best["epoch"]
    assert record["sha256"] == sha256_file(tmp_path / "uninterrupted" / "checkpoint_best_large_step.pt")
    assert set(uninterrupted["data_sha256"]) == {"train", "validation"} and uninterrupted["data_verified"]

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "resumed")
    assert load_tensor_file(tmp_path / "resumed" / "checkpoint_latest.pt", map_location="cpu")["epoch"] == 1
    assert _same_weights(uninterrupted, _train(config, tmp_path, "resumed"))
    assert _logged(tmp_path, "resumed") == ["1", "2", "3"]

    # Crash after epoch 2's log row and best checkpoints, before its latest checkpoint: epoch 2 runs again.
    save = training._save_checkpoint
    _crash_on_saving_latest(monkeypatch, epoch=2, after=False)
    with pytest.raises(_Interrupted):
        _train(config, tmp_path, "crashed")
    monkeypatch.setattr(training, "_save_checkpoint", save)
    assert _logged(tmp_path, "crashed") == ["1", "2"]
    assert _best(tmp_path, "crashed")["epoch"] == 1  # epoch 2's best is held back until its latest is saved
    assert _same_weights(uninterrupted, _train(config, tmp_path, "crashed"))
    assert _logged(tmp_path, "crashed") == ["1", "2", "3"]

    # Crash after epoch 2's latest checkpoint, before its best checkpoints take their names: kept on resume.
    _crash_on_saving_latest(monkeypatch, epoch=2, after=True)
    with pytest.raises(_Interrupted):
        _train(config, tmp_path, "late")
    monkeypatch.setattr(training, "_save_checkpoint", save)
    assert _same_weights(uninterrupted, _train(config, tmp_path, "late"))
    assert _logged(tmp_path, "late") == ["1", "2", "3"]

    reference = _best(tmp_path, "uninterrupted")
    for folder in ("resumed", "crashed", "late"):
        best = _best(tmp_path, folder)
        assert best["epoch"] == reference["epoch"] and _same_weights(reference, best)
        assert not list((tmp_path / folder).glob("*.pending")) and not list((tmp_path / folder).glob("*.tmp"))


def test_a_checkpoint_from_earlier_code_resumes_on_a_new_sequence(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    for key in ("rng_state", "skipped", "best_checkpoints", "data_sha256", "data_verified"):
        del payload[key]  # as written by the first version of the training code
    torch.save(payload, latest)
    rows = training._log_rows(tmp_path / "legacy" / "training.csv")
    rows[0]["skipped"] = "5"
    training._rewrite_log(tmp_path / "legacy" / "training.csv", rows)
    legacy = _train(config, tmp_path, "legacy")
    assert not _same_weights(uninterrupted, legacy)
    assert [row["skipped"] for row in training._log_rows(tmp_path / "legacy" / "training.csv")] == ["5", "5", "5"]


def test_a_finished_run_needs_its_best_checkpoint(tmp_path):
    config = _tiny_training_setup(tmp_path)
    _train(config, tmp_path, "finished")
    _train(config, tmp_path, "finished")  # already complete
    (tmp_path / "finished" / "checkpoint_best_large_step.pt").unlink()
    with pytest.raises(RuntimeError, match="checkpoint_best_large_step.pt"):
        _train(config, tmp_path, "finished")


def test_training_never_overwrites_checkpoints_it_cannot_resume(tmp_path):
    config = _tiny_training_setup(tmp_path)
    output = tmp_path / "released"
    output.mkdir()
    shutil.copyfile(ROOT / "checkpoints/samples/burgers_1d_seed_2027.pt", output / "checkpoint_best_large_step.pt")
    before = _hashes(output)
    with pytest.raises(RuntimeError, match="no checkpoint_latest.pt"):
        training.train(config, tmp_path / "config.yaml", 2027, torch.device("cpu"), output)
    assert _hashes(output) == before  # no runtime record, log or checkpoint was written


def test_training_refuses_data_that_differ_from_their_manifest(tmp_path):
    config = _tiny_training_setup(tmp_path)
    _train(config, tmp_path, "checked")
    with (tmp_path / "data" / "burgers_1d" / "train.pt").open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        _train(config, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_training_checks_the_data_protocol_and_needs_a_manifest(tmp_path):
    config = _tiny_training_setup(tmp_path)
    folder = tmp_path / "data" / "burgers_1d"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["data_config"] = {"split_seeds": {"train": 1102}}  # generated under other settings
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="another problem or data protocol"):
        _train(config, tmp_path, "other_protocol")
    (folder / "manifest.json").unlink()
    with pytest.raises(RuntimeError, match="no manifest.json"):
        _train(config, tmp_path, "unverified")
    assert not (tmp_path / "other_protocol").exists() and not (tmp_path / "unverified").exists()
    output = tmp_path / "unverified"
    training.train(config, tmp_path / "config.yaml", 7, torch.device("cpu"), output, allow_unverified_data=True)
    runtime = json.loads((output / "runtime.json").read_text(encoding="utf-8"))
    assert runtime["data_verified"] is False and set(runtime["data_sha256"]) == {"train", "validation"}
    assert load_tensor_file(output / "checkpoint_latest.pt")["data_verified"] is False


def test_resume_refuses_data_changed_since_the_run_started(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "run")
    _write_data(tmp_path / "data" / "burgers_1d", seed=4)  # regenerated: new files with a matching manifest
    before = _hashes(tmp_path / "run")
    with pytest.raises(RuntimeError, match="train and validation data differ"):
        _train(config, tmp_path, "run")
    assert _hashes(tmp_path / "run") == before  # nothing was changed before the check


def test_moved_data_keep_a_run_resumable(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "moved")
    shutil.move(tmp_path / "data", tmp_path / "relocated")
    moved = {**config, "data": {"directory": str(tmp_path / "relocated")}}
    assert _same_weights(uninterrupted, _train(moved, tmp_path, "moved"))


def test_resume_refuses_best_checkpoints_that_are_not_the_runs_own(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    training.train(config, tmp_path / "config.yaml", 8, torch.device("cpu"), tmp_path / "other")
    released = ROOT / "checkpoints/samples/burgers_1d_seed_2027.pt"

    _train(config, tmp_path, "finished")
    own = tmp_path / "finished" / "checkpoint_best_large_step.pt"
    shutil.copyfile(own, tmp_path / "own_best.pt")
    shutil.copyfile(tmp_path / "other" / "checkpoint_best_large_step.pt", own)  # another seed's best
    before = _hashes(tmp_path / "finished")
    with pytest.raises(RuntimeError, match="missing or has been replaced"):
        _train(config, tmp_path, "finished")
    assert _hashes(tmp_path / "finished") == before
    shutil.copyfile(tmp_path / "own_best.pt", own)
    _train(config, tmp_path, "finished")  # its own best again: already complete

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "interrupted")
    best = tmp_path / "interrupted" / "checkpoint_best_large_step.pt"
    shutil.copyfile(released, best)
    before = _hashes(tmp_path / "interrupted")
    with pytest.raises(RuntimeError, match="missing or has been replaced"):
        _train(config, tmp_path, "interrupted")
    assert _hashes(tmp_path / "interrupted") == before
    best.unlink()  # a lost best checkpoint: resuming would select from the remaining epochs only
    with pytest.raises(RuntimeError, match="missing or has been replaced"):
        _train(config, tmp_path, "interrupted")


def test_a_run_resumes_before_its_first_validation(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    config["training"]["validation_interval"] = 2
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "early")
    latest = load_tensor_file(tmp_path / "early" / "checkpoint_latest.pt")
    assert latest["best_checkpoints"] == {"best_large_step": None, "best_mixed": None}
    foreign = tmp_path / "early" / "checkpoint_best_large_step.pt"
    shutil.copyfile(ROOT / "checkpoints/samples/burgers_1d_seed_2027.pt", foreign)
    with pytest.raises(RuntimeError, match="selected no best_large_step"):
        _train(config, tmp_path, "early")
    foreign.unlink()
    assert _same_weights(uninterrupted, _train(config, tmp_path, "early"))


def test_resume_checks_the_role_recorded_in_each_checkpoint(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    _train(config, tmp_path, "finished")
    run = tmp_path / "finished"
    shutil.copyfile(run / "checkpoint_latest.pt", tmp_path / "latest.pt")
    shutil.copyfile(run / "checkpoint_best_large_step.pt", run / "checkpoint_latest.pt")  # a best in the latest slot
    before = _hashes(run)
    with pytest.raises(RuntimeError, match="not the run's latest checkpoint"):
        _train(config, tmp_path, "finished")
    assert _hashes(run) == before

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    for key in ("best_checkpoints", "data_sha256", "data_verified"):
        del payload[key]  # as written by the previous version, which recorded roles but no hashes
    torch.save(payload, latest)
    best = tmp_path / "legacy" / "checkpoint_best_large_step.pt"
    shutil.copyfile(tmp_path / "legacy" / "checkpoint_best_mixed.pt", best)  # the other best in its place
    with pytest.raises(RuntimeError, match="is a best_mixed checkpoint"):
        _train(config, tmp_path, "legacy")


def test_the_log_must_hold_every_completed_epoch(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    _train(config, tmp_path, "finished")
    log = tmp_path / "finished" / "training.csv"
    training._rewrite_log(log, training._log_rows(log)[1:])  # the row of epoch 1 is lost
    with pytest.raises(RuntimeError, match="one row for each of the epochs 1 to 3"):
        _train(config, tmp_path, "finished")

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    for key in ("best_checkpoints", "data_sha256", "data_verified"):
        del payload[key]
    torch.save(payload, latest)
    log = tmp_path / "legacy" / "training.csv"
    training._rewrite_log(log, [])  # an earlier version could lose a row; its run is still resumed
    assert _train(config, tmp_path, "legacy")["epoch"] == 3


def test_a_checkpoint_from_earlier_code_still_refuses_another_runs_best(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    training.train(config, tmp_path / "config.yaml", 8, torch.device("cpu"), tmp_path / "other")
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    for key in ("best_checkpoints", "data_sha256", "data_verified"):
        del payload[key]  # as written by the previous version
    torch.save(payload, latest)
    best = tmp_path / "legacy" / "checkpoint_best_large_step.pt"
    shutil.copyfile(tmp_path / "other" / "checkpoint_best_large_step.pt", best)
    with pytest.raises(RuntimeError, match="not a checkpoint of this run"):
        _train(config, tmp_path, "legacy")
    best.unlink()
    with pytest.raises(RuntimeError, match="is missing"):
        _train(config, tmp_path, "legacy")


# Evaluation -------------------------------------------------------------------------------

def test_evaluation_labels_separate_trained_controls_from_inference_interventions():
    config = {"evaluation": {"method_label": "CFL-conditioned attention"}}
    assert method_label(config, "learned", "learned") == "CFL-conditioned attention"
    assert method_label(config, "uniform", "uniform") == "Trained control: uniform aggregation"
    assert method_label(config, "learned", "uniform") == "Inference intervention: uniform weights"
    assert method_label(config, "cfl_blind", "cfl_blind") == "Trained control: CFL-blind"
    assert method_label(config, "learned", "cfl_blind") == "Inference intervention: CFL-blind"
    with pytest.raises(ValueError, match="trained with the 'uniform' intervention"):
        method_label(config, "uniform", "learned")
    with pytest.raises(ValueError, match="No evaluation is defined"):
        method_label(config, "learned", "frozen_center")


def test_evaluation_reads_how_a_checkpoint_was_trained_and_selected():
    assert training_intervention({"training_intervention": "uniform", "variant": "primary"}) == "uniform"
    assert training_intervention({"variant": "uniform"}) == "uniform"
    assert training_intervention({"variant": "ordered_stencil_mlp"}) == "learned"
    assert training_intervention({}) == "learned"
    with pytest.raises(ValueError, match="Unknown checkpoint variant"):
        training_intervention({"variant": "other"})
    assert checkpoint_selection({"selection": "best_large_step"}, Path("burgers_1d_seed_2027.pt")) == "best_large_step"
    assert checkpoint_selection({}, Path("run/checkpoint_best_mixed.pt")) == "best_mixed"
    assert checkpoint_selection({}, Path("weights.pt")) is None


def _tiny_evaluation(tmp_path: Path) -> tuple[dict, Path]:
    config_path = ROOT / "configs/production/burgers_1d.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sample = load_tensor_file(ROOT / "data/samples/burgers_1d.pt")
    folder = tmp_path / "data" / "burgers_1d"
    folder.mkdir(parents=True)
    torch.save({"states": sample["states"][:1, :2], "dt_base": sample["dt_base"][:1],
                "parameters": {key: value[:1] for key, value in sample["parameters"].items()},
                "metadata": sample["metadata"]}, folder / "test.pt")
    config["data"].update(directory=str(folder.parent), base_frames=1)
    config["evaluation"].update(cfl_values=[0.4], batch_size=1, timing_samples=1, timing_warmup=0, timing_repeats=1)
    return config, config_path


FROZEN = ROOT / "checkpoints/samples/burgers_1d_frozen_paper.pt"


def test_evaluation_refuses_other_model_settings(tmp_path):
    config, config_path = _tiny_evaluation(tmp_path)
    config["model"]["heads"] = 2  # the same tensor shapes, but another model
    with pytest.raises(ValueError, match="model settings"):
        evaluate(config, config_path, FROZEN, torch.device("cpu"), tmp_path / "out", include_baselines=False)
    assert not (tmp_path / "out").exists()


def test_evaluation_publishes_a_complete_new_folder_or_nothing(monkeypatch, tmp_path):
    config, config_path = _tiny_evaluation(tmp_path)
    used = tmp_path / "used"
    used.mkdir()
    (used / "summary.csv").write_text("earlier results\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        evaluate(config, config_path, FROZEN, torch.device("cpu"), used, include_baselines=False)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(evaluation, "save_json", fail)
    with pytest.raises(OSError, match="disk full"):
        evaluate(config, config_path, FROZEN, torch.device("cpu"), tmp_path / "failed", include_baselines=False)
    monkeypatch.undo()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data", "used"]  # no partial folder left
    output = tmp_path / "new"
    evaluate(config, config_path, FROZEN, torch.device("cpu"), output, include_baselines=False,
             attention_intervention="uniform")
    assert sorted(path.name for path in output.iterdir()) == ["metadata.json", "per_sample.csv", "summary.csv"]
    (tmp_path / "reference").mkdir()  # the published folder has the permissions of an ordinary new folder
    assert output.stat().st_mode == (tmp_path / "reference").stat().st_mode
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["method_label"] == "Inference intervention: uniform weights"
    assert metadata["checkpoint_sha256"] == sha256_file(FROZEN) and metadata["model_config"]["heads"] == 4
    assert metadata["test_data_sha256"] == sha256_file(tmp_path / "data" / "burgers_1d" / "test.pt")
    assert metadata["test_data_verified"] is False  # no manifest beside these test data


def test_evaluation_records_the_bytes_it_used(monkeypatch, tmp_path):
    config, config_path = _tiny_evaluation(tmp_path)
    folder = tmp_path / "data" / "burgers_1d"
    manifest = {"problem": "burgers_1d", "data_config": dict(config["data"]),
                "splits": {"test": {"sha256": sha256_file(folder / "test.pt")}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    checkpoint = tmp_path / "weights.pt"
    shutil.copyfile(FROZEN, checkpoint)
    original = sha256_file(checkpoint)
    summarize = evaluation._summarize

    def replace_weights_meanwhile(records):  # another process replaces the file during the evaluation
        shutil.copyfile(ROOT / "checkpoints/samples/burgers_1d_seed_2027.pt", checkpoint)
        return summarize(records)

    monkeypatch.setattr(evaluation, "_summarize", replace_weights_meanwhile)
    evaluate(config, config_path, checkpoint, torch.device("cpu"), tmp_path / "out", include_baselines=False)
    metadata = json.loads((tmp_path / "out" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["checkpoint_sha256"] == original != sha256_file(checkpoint)
    assert metadata["test_data_verified"] is True

    with (folder / "test.pt").open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        evaluate(config, config_path, FROZEN, torch.device("cpu"), tmp_path / "refused", include_baselines=False)
    assert not (tmp_path / "refused").exists()
