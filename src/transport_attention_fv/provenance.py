"""Checkpoint identity, run records and the publication of result folders.

A command that writes results also writes a record, a JSON file that names the checkpoint
(its file SHA-256 and a hash of the loaded weights), the run it belongs to, the
interventions and the SHA-256 of every file the command wrote. Results are computed in a
staging folder and published together, the record last, so a run that fails leaves the
previous result as it was. Writing into a standard run folder requires a checkpoint of that
run, and aggregation accepts a result only when its record is complete and matches the
folder it sits in.

Standard run folders are ``<root>/<problem>/seed_<n>`` (variant ``main``) and
``<root>/<problem>/ablations/<variant>/seed_<n>``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from .utils import save_json, sha256_file

RECORD_VERSION = 2
PROBLEMS = ("burgers_1d", "burgers_2d", "shallow_water_1d")
INTERVENTION_NAMES = {
    "learned": "learned attention",
    "uniform": "uniform attention",
    "cfl_blind": "CFL-blind",
    "cfl_blind_full": "CFL-blind, all inputs",
    "frozen_center": "centre-only attention",
}
# Released checkpoints record a ``variant``; training checkpoints record their intervention.
# The ordered-stencil MLP control is trained without any intervention.
_VARIANT_INTERVENTIONS = {
    "primary": "learned", "main": "learned", "learned": "learned", "ordered_stencil_mlp": "learned",
    "cfl_blind": "cfl_blind", "uniform": "uniform",
}
_SEED_FOLDER = re.compile(r"seed_(\d+)")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def weights_sha256(model: torch.nn.Module) -> str:
    """Hash of a model's loaded parameters and buffers, whatever file format held them."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous().reshape(-1)
        digest.update(f"{name}|{data.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(data.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _selection_from_name(checkpoint: str | Path | None) -> str | None:
    stem = None if checkpoint is None else Path(checkpoint).stem
    return stem[len("checkpoint_"):] if stem and stem.startswith("checkpoint_") else None


def checkpoint_provenance(payload: dict, config: dict, checkpoint: str | Path | None = None) -> dict:
    """Describe a checkpoint and check it against the configuration that builds its model.

    Training checkpoints carry their configuration and training intervention; released
    checkpoints carry ``problem``, ``model_config`` and ``variant``. Loading weights into a
    model built from a different configuration gives a different flux without any error,
    so every problem and model configuration the checkpoint records must match ``config``,
    and its recorded training intervention must agree with its variant.
    """
    nested = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    problems = {source: value for source, value in
                (("problem", payload.get("problem")), ("config.problem", nested.get("problem")))
                if value is not None}
    for source, value in problems.items():
        if value != config["problem"]:
            raise ValueError(f"The checkpoint's {source} is {value!r}; the configuration is for {config['problem']!r}")
    models = {source: value for source, value in
              (("model_config", payload.get("model_config")), ("config.model", nested.get("model")))
              if value is not None}
    for source, value in models.items():
        if value != config["model"]:
            keys = sorted(key for key in set(value) | set(config["model"])
                          if value.get(key) != config["model"].get(key))
            raise ValueError(f"The checkpoint's {source} differs from the configuration in {keys}")
    variant = payload.get("variant")
    from_variant = _VARIANT_INTERVENTIONS.get(variant)
    recorded = payload.get("training_intervention")
    if recorded is not None and from_variant is not None and recorded != from_variant:
        raise ValueError(f"The checkpoint records training intervention {recorded!r} but variant {variant!r}")
    return {
        "problem": config["problem"],
        "problem_recorded": bool(problems),
        "checkpoint": None if checkpoint is None else Path(checkpoint).name,
        "checkpoint_sha256": None if checkpoint is None else sha256_file(checkpoint),
        "checkpoint_seed": payload.get("seed"),
        "checkpoint_selection": payload.get("selection") or _selection_from_name(checkpoint),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_variant": variant,
        "training_intervention": recorded or from_variant,
        "model_config_sha256": _canonical_sha256(config["model"]),
        "model_config_checked": bool(models),
    }


def _same_computation(problem: str, first: str, second: str) -> bool:
    # cfl_blind and cfl_blind_full differ only in the 2D Burgers model.
    blind = {"cfl_blind", "cfl_blind_full"}
    return first == second or (problem != "burgers_2d" and first in blind and second in blind)


def _name(problem: str, intervention: str) -> str:
    if problem != "burgers_2d" and intervention == "cfl_blind_full":
        intervention = "cfl_blind"
    return INTERVENTION_NAMES[intervention]


def evaluation_label(config: dict, attention_intervention: str, training_intervention: str | None,
                     retrained: bool | None = None) -> str:
    """Name an evaluated method by how it was trained and how it is evaluated.

    ``retrained`` states whether the caller expects a control retrained with an
    intervention. It must agree with the checkpoint's own record where that exists and is
    required where it does not. In the 1D models ``cfl_blind`` and ``cfl_blind_full`` are
    the same computation and get the same name.
    """
    problem = config["problem"]
    if training_intervention is None:
        if retrained is None:
            raise ValueError("The checkpoint does not record its training intervention; state whether it is a retrained ablation")
        if retrained and attention_intervention == "learned":
            raise ValueError("A retrained ablation evaluated with learned attention needs its training intervention recorded")
        training_intervention = attention_intervention if retrained else "learned"
    elif retrained is not None and retrained != (training_intervention != "learned"):
        raise ValueError(
            f"The checkpoint was trained with {training_intervention!r}, so it "
            f"{'is' if training_intervention != 'learned' else 'is not'} a retrained ablation"
        )
    evaluated_as_trained = _same_computation(problem, training_intervention, attention_intervention)
    if training_intervention == "learned":
        if evaluated_as_trained:
            return str(config["evaluation"].get("method_label", "CFL-conditioned attention"))
        return f"Inference-time intervention: {_name(problem, attention_intervention)}"
    label = f"Retrained ablation: {_name(problem, training_intervention)}"
    return label if evaluated_as_trained else f"{label}, evaluated with {_name(problem, attention_intervention)}"


def run_folder_identity(folder: str | Path) -> dict | None:
    """Problem, seed and variant of the standard run folder that ``folder`` is, or holds a result of.

    ``folder`` may be the run folder itself or one of its result folders (``evaluation``,
    ``diagnostics``, ``generalization``). Any other folder gives ``None``.
    """
    path = Path(folder).resolve()
    for candidate in (path, path.parent):
        match = _SEED_FOLDER.fullmatch(candidate.name)
        if match is None:
            continue
        parent = candidate.parent
        if parent.parent.name == "ablations" and parent.parent.parent.name in PROBLEMS:
            return {"problem": parent.parent.parent.name, "seed": int(match.group(1)), "variant": parent.name}
        if parent.name in PROBLEMS:
            return {"problem": parent.name, "seed": int(match.group(1)), "variant": "main"}
    return None


def expected_training(variant: str) -> str:
    return "learned" if variant == "main" else variant


def require_run_identity(provenance: dict, folder: str | Path, evaluated: str | None = None) -> dict | None:
    """Refuse, before anything is computed, a checkpoint that is not the run its results would join.

    Only standard run folders are constrained. There the checkpoint must record the
    folder's problem, its seed and its variant's training intervention, and an evaluation
    must use that same intervention. A checkpoint without a seed, such as the frozen paper
    checkpoint, belongs in a folder of its own.
    """
    identity = run_folder_identity(folder)
    if identity is None:
        return None
    expected = expected_training(identity["variant"])
    problems = []
    if not provenance.get("problem_recorded") or provenance.get("problem") != identity["problem"]:
        problems.append(f"the checkpoint does not record problem {identity['problem']!r}")
    if not provenance.get("model_config_checked"):
        problems.append("the checkpoint records no model configuration")
    seed = provenance.get("checkpoint_seed")
    if seed is None or int(seed) != identity["seed"]:
        problems.append(f"the checkpoint's seed is {seed}")
    if provenance.get("training_intervention") != expected:
        problems.append(f"the checkpoint was trained with {provenance.get('training_intervention')!r}, not {expected!r}")
    if evaluated is not None and evaluated != expected:
        problems.append(f"the evaluation would use {evaluated!r}, not {expected!r}")
    if problems:
        raise ValueError(
            f"{folder} belongs to {identity['problem']} seed {identity['seed']} ({identity['variant']}), but "
            + "; ".join(problems) + ". Write these results to a folder of their own."
        )
    return identity


def existing_outputs(folder: str | Path, owned: Iterable[str]) -> list[str]:
    """The files of ``owned`` that already exist in ``folder``."""
    return sorted(name for name in owned if (Path(folder) / name).exists())


class StagedOutputs:
    """Write a command's files into a staging folder and publish them together, record last.

    Inside the ``with`` block, write files to ``stage.path`` and fill ``stage.record``. On
    success the record gains ``record_version``, ``status: complete`` and the SHA-256 of
    each file; the final folder first receives the record with ``status: publishing``, then
    the files, then the complete record, so an interrupted publication is never taken for
    a result. Files the command owns but did not write this time are removed; files of
    other commands stay. If the block raises, nothing in the final folder changes.
    """

    def __init__(self, final: str | Path, owned: Iterable[str], record_name: str = "metadata.json") -> None:
        self.final = Path(final)
        self.record_name = record_name
        self.owned = frozenset(owned) - {record_name}
        self.record: dict[str, Any] = {}

    def __enter__(self):
        self.final.parent.mkdir(parents=True, exist_ok=True)
        self.path = self.final.parent / f".{self.final.name}.staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.path.mkdir()
        return self

    def __exit__(self, kind, value, traceback) -> bool:
        try:
            if kind is None:
                self._publish()
        finally:
            shutil.rmtree(self.path, ignore_errors=True)
        return False

    def _publish(self) -> None:
        written = sorted(path.name for path in self.path.iterdir())
        unexpected = sorted(set(written) - self.owned)
        if not written:
            raise ValueError(f"{self.final}: nothing was written")
        if unexpected:
            raise ValueError(f"{self.final}: unexpected outputs {unexpected}")
        record = {**self.record, "record_version": RECORD_VERSION, "status": "complete",
                  "files": {name: sha256_file(self.path / name) for name in written}}
        self.final.mkdir(parents=True, exist_ok=True)
        save_json(self.final / self.record_name, {**record, "status": "publishing"})
        for name in written:
            os.replace(self.path / name, self.final / name)
        for name in sorted(self.owned - set(written)):
            (self.final / name).unlink(missing_ok=True)
        save_json(self.final / self.record_name, record)


def check_run_record(result: str | Path, record_name: str, problem: str, seed: int, variant: str = "main",
                     evaluated: str | None = None, allow_legacy: bool = False) -> dict | None:
    """Check the record beside a result before the result is aggregated.

    The record must be complete, name the folder's problem and seed, the training
    intervention of its variant and, for an evaluation, the same evaluated intervention;
    every file it lists must be present with its recorded SHA-256. A result written before
    records existed is refused unless ``allow_legacy`` is set; then it is accepted only if
    none of the fields it has conflicts with the folder, and ``None`` is returned so the
    caller can list it as unverified.
    """
    result = Path(result)
    path = result.parent / record_name
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    expected = expected_training(variant)
    if not record or "record_version" not in record:
        if not allow_legacy:
            raise ValueError(
                f"{result}: no run record ({record_name}); rerun it with this version, "
                "or pass --allow-legacy to include it as unverified"
            )
        record = record or {}
        conflicts = [
            f"{field} is {record[field]!r}" for field, wanted in
            (("problem", problem), ("training_intervention", expected), ("attention_intervention", evaluated))
            if wanted is not None and record.get(field) not in (None, wanted)
        ]
        if record.get("checkpoint_seed") is not None and int(record["checkpoint_seed"]) != int(seed):
            conflicts.append(f"checkpoint_seed is {record['checkpoint_seed']}")
        if conflicts:
            raise ValueError(f"{result}: the folder holds {problem} seed {seed} ({variant}), but " + "; ".join(conflicts))
        return None
    problems = []
    if record.get("status") != "complete":
        problems.append(f"its status is {record.get('status')!r}")
    if record.get("problem") != problem:
        problems.append(f"problem is {record.get('problem')!r}")
    if record.get("checkpoint_seed") is None or int(record["checkpoint_seed"]) != int(seed):
        problems.append(f"checkpoint_seed is {record.get('checkpoint_seed')}")
    if record.get("training_intervention") != expected:
        problems.append(f"training_intervention is {record.get('training_intervention')!r}")
    if evaluated is not None and record.get("attention_intervention") != evaluated:
        problems.append(f"attention_intervention is {record.get('attention_intervention')!r}")
    files = record.get("files") or {}
    if result.name not in files:
        problems.append(f"it does not list {result.name}")
    for name, digest in sorted(files.items()):
        file = result.parent / name
        if not file.exists():
            problems.append(f"{name} is missing")
        elif sha256_file(file) != digest:
            problems.append(f"{name} differs from its recorded SHA-256")
    if problems:
        raise ValueError(f"{result}: the folder holds {problem} seed {seed} ({variant}), but " + "; ".join(problems))
    return record


def require_same_weights(records: Iterable[dict | None], where: str) -> None:
    """Refuse records of one run that name different weights or model configurations."""
    checked = [record for record in records if record]
    for field in ("weights_sha256", "model_config_sha256"):
        values = {record.get(field) for record in checked}
        if len(values) > 1:
            raise ValueError(f"{where}: the results of this run disagree on {field}")
