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

from transport_attention_fv import training
from transport_attention_fv.data import check_existing_split
from transport_attention_fv.evaluation import (
    checkpoint_selection,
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


# Training ---------------------------------------------------------------------------------

def _tiny_training_setup(tmp_path: Path) -> dict:
    generator = torch.Generator().manual_seed(3)
    cells = torch.arange(32) / 32
    folder = tmp_path / "data" / "burgers_1d"
    folder.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 8), ("validation", 4)):
        phase = 2 * torch.pi * torch.rand(count, 1, 1, generator=generator)
        amplitude = 0.5 + 0.5 * torch.rand(count, 1, 1, generator=generator)
        drift = torch.arange(9).view(1, -1, 1) / 64
        states = amplitude * torch.sin(2 * torch.pi * (cells.view(1, 1, -1) - drift) + phase)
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
    assert _best(tmp_path, "uninterrupted")["selection"] == "best_large_step"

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
    del payload["rng_state"], payload["skipped"]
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
    folder = tmp_path / "data" / "burgers_1d"
    manifest = {"problem": "burgers_1d",
                "splits": {split: {"sha256": sha256_file(folder / f"{split}.pt")} for split in ("train", "validation")}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _train(config, tmp_path, "checked")
    with (folder / "train.pt").open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(RuntimeError, match="does not match"):
        _train(config, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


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
