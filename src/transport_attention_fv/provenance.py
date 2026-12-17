"""Identify checkpoints and the run folders that their results belong to."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .utils import sha256_file

INTERVENTION_NAMES = {
    "cfl_blind": "CFL-blind",
    "cfl_blind_full": "CFL-blind, all inputs",
    "uniform": "uniform attention",
}
# Released checkpoints record a ``variant``; training checkpoints record their intervention.
_VARIANT_INTERVENTIONS = {"primary": "learned", "main": "learned", "learned": "learned",
                          "cfl_blind": "cfl_blind", "uniform": "uniform"}


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def checkpoint_provenance(payload: dict, config: dict, checkpoint: str | Path | None = None) -> dict:
    """Describe a checkpoint and check it against the configuration that builds its model.

    Training checkpoints carry their configuration and training intervention; released
    checkpoints carry ``model_config`` and ``variant``. Loading weights into a model built
    from a different configuration gives a different flux without any error, so a
    checkpoint whose problem or model configuration differs from ``config`` is refused.
    """
    problem = payload.get("problem")
    if problem is not None and problem != config["problem"]:
        raise ValueError(f"The checkpoint is for {problem!r}, the configuration for {config['problem']!r}")
    model_config = payload.get("model_config")
    if model_config is None and isinstance(payload.get("config"), dict):
        model_config = payload["config"].get("model")
    if model_config is not None and model_config != config["model"]:
        keys = sorted(key for key in set(model_config) | set(config["model"])
                      if model_config.get(key) != config["model"].get(key))
        raise ValueError(f"The checkpoint's model configuration differs from the configuration in {keys}")
    variant = payload.get("variant")
    trained = payload.get("training_intervention") or _VARIANT_INTERVENTIONS.get(variant)
    return {
        "problem": problem or config["problem"],
        "checkpoint": None if checkpoint is None else Path(checkpoint).name,
        "checkpoint_sha256": None if checkpoint is None else sha256_file(checkpoint),
        "checkpoint_seed": payload.get("seed"),
        "checkpoint_selection": payload.get("selection"),
        "checkpoint_variant": variant,
        "training_intervention": trained,
        "model_config_sha256": _canonical_sha256(config["model"]),
        "model_config_checked": model_config is not None,
    }


def evaluation_label(config: dict, attention_intervention: str, training_intervention: str | None,
                     retrained: bool | None = None) -> str:
    """Name an evaluated method, keeping retrained ablations apart from inference-time changes.

    ``retrained`` states what the caller expects; it must agree with the checkpoint's own
    record where that record exists, and is required where it does not.
    """
    if attention_intervention == "learned":
        return str(config["evaluation"].get("method_label", "CFL-conditioned attention"))
    name = INTERVENTION_NAMES[attention_intervention]
    if training_intervention is not None:
        recorded = training_intervention == attention_intervention
        if retrained is not None and retrained != recorded:
            raise ValueError(
                f"The checkpoint was trained with {training_intervention!r}; evaluating it with "
                f"{attention_intervention!r} is {'a retrained ablation' if recorded else 'an inference-time intervention'}"
            )
        retrained = recorded
    elif retrained is None:
        raise ValueError("The checkpoint does not record its training intervention; state whether it is a retrained ablation")
    return f"Retrained ablation: {name}" if retrained else f"Inference-time intervention: {name}"


def check_run_identity(result: str | Path, problem: str, seed: int, variant: str = "main") -> None:
    """Refuse results whose record does not belong to the run folder they are in.

    The folder gives the problem, the seed and the variant (``main`` or a retrained
    ablation such as ``cfl_blind``). Where ``metadata.json`` records the checkpoint's
    problem and seed, or the training and evaluation interventions, each must match.
    Results written before these records existed carry no ``metadata.json`` and pass.
    """
    metadata = Path(result).parent / "metadata.json"
    if not metadata.exists():
        return
    record = json.loads(metadata.read_text(encoding="utf-8"))
    recorded_problem, recorded_seed = record.get("problem"), record.get("checkpoint_seed")
    if (recorded_problem is not None and recorded_problem != problem) or (
            recorded_seed is not None and int(recorded_seed) != int(seed)):
        raise ValueError(
            f"{result}: results of {recorded_problem}, seed {recorded_seed}, sit in the folder of {problem}, seed {seed}"
        )
    expected = "learned" if variant == "main" else variant
    for field in ("training_intervention", "attention_intervention"):
        value = record.get(field)
        if value is not None and value != expected:
            raise ValueError(f"{result}: {field} is {value!r}, but the folder holds the {variant!r} runs")
