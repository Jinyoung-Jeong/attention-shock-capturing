"""Checks for the interventions, provenance records, resumed training and data reuse."""
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
import yaml

from transport_attention_fv import training
from transport_attention_fv.data import check_existing_split
from transport_attention_fv.models import build_model
from transport_attention_fv.provenance import (
    check_run_identity,
    checkpoint_provenance,
    evaluation_label,
)
from transport_attention_fv.utils import load_tensor_file, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 16, "heads": 4, "decoder_width": 16}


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


CONFIG = {"problem": "burgers_1d", "model": {"d_model": 32, "heads": 4},
          "evaluation": {"method_label": "Learned method"}}


def test_evaluation_labels_keep_retrained_and_inference_time_runs_apart():
    assert evaluation_label(CONFIG, "learned", "learned") == "Learned method"
    assert evaluation_label(CONFIG, "cfl_blind", "learned") == "Inference-time intervention: CFL-blind"
    assert evaluation_label(CONFIG, "cfl_blind", "cfl_blind") == "Retrained ablation: CFL-blind"
    assert evaluation_label(CONFIG, "uniform", None, retrained=True) == "Retrained ablation: uniform attention"
    with pytest.raises(ValueError, match="inference-time intervention"):
        evaluation_label(CONFIG, "cfl_blind", "learned", retrained=True)
    with pytest.raises(ValueError, match="does not record"):
        evaluation_label(CONFIG, "uniform", None)


def test_checkpoint_provenance_refuses_another_problem_or_model(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"problem": "burgers_1d", "seed": 2027, "variant": "primary",
                "model_config": dict(CONFIG["model"])}, path)
    record = checkpoint_provenance(load_tensor_file(path, map_location="cpu"), CONFIG, path)
    assert record["checkpoint_seed"] == 2027
    assert record["training_intervention"] == "learned"
    assert record["checkpoint_sha256"] == sha256_file(path)
    assert record["model_config_checked"]
    trained = checkpoint_provenance({"config": CONFIG, "training_intervention": "cfl_blind"}, CONFIG)
    assert trained["training_intervention"] == "cfl_blind"
    with pytest.raises(ValueError, match="model configuration"):
        checkpoint_provenance({"model_config": {"d_model": 16, "heads": 4}}, CONFIG)
    with pytest.raises(ValueError, match="burgers_2d"):
        checkpoint_provenance({"problem": "burgers_2d"}, CONFIG)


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


def test_aggregation_refuses_results_filed_under_another_run(tmp_path):
    folder = tmp_path / "burgers_1d" / "seed_2028" / "evaluation"
    folder.mkdir(parents=True)
    summary = folder / "summary.csv"
    summary.write_text("cfl\n1.6\n", encoding="utf-8")
    check_run_identity(summary, "burgers_1d", 2028)  # older runs have no record

    def record(**fields):
        (folder / "metadata.json").write_text(json.dumps(
            {"problem": "burgers_1d", "checkpoint_seed": 2027, "training_intervention": "learned",
             "attention_intervention": "learned", **fields}), encoding="utf-8")

    record()
    with pytest.raises(ValueError, match="seed 2027"):
        check_run_identity(summary, "burgers_1d", 2028)
    check_run_identity(summary, "burgers_1d", 2027)
    with pytest.raises(ValueError, match="cfl_blind"):
        check_run_identity(summary, "burgers_1d", 2027, variant="cfl_blind")
    record(attention_intervention="cfl_blind")  # an inference-time change filed as a main run
    with pytest.raises(ValueError, match="cfl_blind"):
        check_run_identity(summary, "burgers_1d", 2027)
    record(training_intervention="cfl_blind", attention_intervention="cfl_blind")
    check_run_identity(summary, "burgers_1d", 2027, variant="cfl_blind")


def _diagnose(monkeypatch, *arguments: str) -> None:
    namespace = runpy.run_path(str(ROOT / "scripts" / "diagnose.py"), run_name="diagnose_under_test")
    monkeypatch.setattr(sys, "argv", ["diagnose.py", *arguments])
    namespace["main"]()


def test_diagnostics_need_their_own_folder(monkeypatch, tmp_path, capsys):
    config = str(ROOT / "configs" / "production" / "burgers_1d.yaml")
    other = str(tmp_path / "other.pt")
    with pytest.raises(SystemExit):
        _diagnose(monkeypatch, "--config", config, "--checkpoint", other)
    assert "needs its own --output" in capsys.readouterr().err
    (tmp_path / "interventions.csv").write_text("mode\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _diagnose(monkeypatch, "--config", config, "--checkpoint", other, "--output", str(tmp_path))
    assert "already holds diagnostics" in capsys.readouterr().err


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


def test_resumed_training_matches_an_uninterrupted_run(monkeypatch, tmp_path):
    config = _tiny_training_setup(tmp_path)
    uninterrupted = _train(config, tmp_path, "uninterrupted")
    assert uninterrupted["epoch"] == 3 and "rng_state" in uninterrupted and "skipped" in uninterrupted

    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "resumed")
    assert load_tensor_file(tmp_path / "resumed" / "checkpoint_latest.pt", map_location="cpu")["epoch"] == 1
    resumed = _train(config, tmp_path, "resumed")
    for name, value in uninterrupted["model"].items():
        assert torch.equal(value, resumed["model"][name]), name

    # A checkpoint without the random state (as written before this change) resumes on another sequence.
    _interrupt_after_first_epoch(monkeypatch, config, tmp_path, "legacy")
    latest = tmp_path / "legacy" / "checkpoint_latest.pt"
    payload = load_tensor_file(latest, map_location="cpu")
    del payload["rng_state"], payload["skipped"]
    torch.save(payload, latest)
    legacy = _train(config, tmp_path, "legacy")
    assert any(not torch.equal(value, legacy["model"][name]) for name, value in uninterrupted["model"].items())
