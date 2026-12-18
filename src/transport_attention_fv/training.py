from __future__ import annotations

import copy
import csv
import hashlib
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import TrajectoryDataset, check_data
from .models import build_model
from .numerics import conservative_update_1d, conservative_update_2d
from .utils import (
    load_tensor_file,
    resolve_path,
    runtime_manifest,
    save_json,
    seed_everything,
    sha256_file,
)


def advance_model(problem: str, model: nn.Module, state: torch.Tensor, dt: torch.Tensor, batch: dict, intervention: str = "learned") -> torch.Tensor:
    if problem == "burgers_1d":
        scale = dt * state.shape[-1]
        flux = model(state, scale, intervention=intervention)
        return conservative_update_1d(state, flux, scale)
    if problem == "burgers_2d":
        nx, ny = state.shape[-1], state.shape[-2]
        sx, sy = dt * nx, dt * ny
        fx, fy = model(state, sx, sy, batch["beta_x"], batch["beta_y"], intervention=intervention)
        return conservative_update_2d(state, fx, fy, sx, sy)
    if problem == "shallow_water_1d":
        scale = dt * state.shape[-2]
        flux = model(state, scale, intervention=intervention)
        return conservative_update_1d(state, flux, scale)
    raise ValueError(problem)


def gradient_weighted_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    coefficient: float,
    component_scales: list[float] | tuple[float, ...] | None = None,
) -> torch.Tensor:
    scaled_prediction, scaled_target = prediction, target
    if component_scales is not None:
        scales = torch.as_tensor(component_scales, dtype=target.dtype, device=target.device)
        if target.shape[-1] != scales.numel():
            raise ValueError(f"component_scales={component_scales} do not match target shape {target.shape}")
        scaled_prediction = prediction / scales
        scaled_target = target / scales
    if scaled_target.ndim == 3 and scaled_target.shape[-1] != 2:  # scalar field on a 2D grid
        gradient = (scaled_target - torch.roll(scaled_target, 1, -1)).abs()
        gradient = gradient + (scaled_target - torch.roll(scaled_target, 1, -2)).abs()
    else:
        cell_dim = -2 if scaled_target.shape[-1] == 2 and scaled_target.ndim >= 3 else -1
        gradient = (scaled_target - torch.roll(scaled_target, 1, cell_dim)).abs()
    if scaled_target.shape[-1] == 2 and scaled_target.ndim >= 3:
        gradient = gradient.mean(-1, keepdim=True)
    weight = 1 + coefficient * gradient / gradient.mean().clamp_min(1.0e-8)
    return (weight * (scaled_prediction - scaled_target).square()).mean()


def rollout_loss(
    problem: str,
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    stride: int,
    rollout_steps: int,
    gradient_weight: float,
    intervention: str = "learned",
    component_scales: list[float] | tuple[float, ...] | None = None,
) -> torch.Tensor:
    trajectories = batch["states"]
    available = trajectories.shape[1] - 1 - rollout_steps * stride
    start = int(torch.randint(0, max(available + 1, 1), (1,)))
    state = trajectories[:, start]
    dt = batch["dt_base"] * stride
    losses = []
    for step in range(1, rollout_steps + 1):
        state = advance_model(problem, model, state, dt, batch, intervention=intervention)
        target = trajectories[:, start + step * stride]
        losses.append(gradient_weighted_mse(
            state, target, gradient_weight, component_scales=component_scales
        ))
    return torch.stack(losses).mean()


@torch.no_grad()
def validation_metrics(
    problem: str, model: nn.Module, loader: DataLoader, stride: int, steps: int,
    device: torch.device, intervention: str = "learned",
    component_scales: list[float] | tuple[float, ...] | None = None,
) -> dict[str, float]:
    errors, failures = [], 0
    for raw in loader:
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in raw.items()}
        state = batch["states"][:, 0]
        dt = batch["dt_base"] * stride
        for _ in range(steps):
            state = advance_model(problem, model, state, dt, batch, intervention=intervention)
        target = batch["states"][:, steps * stride]
        difference = state - target
        if component_scales is not None:
            scales = torch.as_tensor(component_scales, dtype=state.dtype, device=state.device)
            difference = difference / scales
        reduce_dims = tuple(range(1, state.ndim))
        sample_error = difference.square().mean(reduce_dims).sqrt()
        valid = torch.isfinite(sample_error)
        if problem == "shallow_water_1d":
            valid &= state[..., 0].amin(-1) > 0
        failures += int((~valid).sum())
        errors.extend(sample_error[valid].cpu().tolist())
    median = float(torch.tensor(errors).median()) if errors else math.inf
    return {"failures": failures, "samples": len(loader.dataset), "median_l2": median}


def _rollout_curriculum(epoch: int, epochs: int, minimum: int, maximum: int) -> int:
    if epochs <= 1:
        return maximum
    fraction = epoch / (epochs - 1)
    return min(maximum, minimum + int(round(fraction * (maximum - minimum))))


LOG_FIELDS = ["epoch", "rollout", "loss", "val_failures", "val_l2", "lr", "skipped"]
BEST_CHECKPOINTS = {"best_large_step": "checkpoint_best_large_step.pt", "best_mixed": "checkpoint_best_mixed.pt"}
DATA_SPLITS = ("train", "validation")


def capture_rng_state() -> dict[str, Any]:
    """Random-number states of Python, NumPy and PyTorch, stored as checkpoint-safe values."""
    version, python_state, gauss = random.getstate()
    _, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python_version": int(version),
        "python_state": torch.tensor(python_state, dtype=torch.int64),
        "python_gauss": gauss,
        "numpy_keys": torch.from_numpy(keys.astype(np.int64)),
        "numpy_position": int(position),
        "numpy_has_gauss": int(has_gauss),
        "numpy_cached_gaussian": float(cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore the states saved by :func:`capture_rng_state`."""
    random.setstate((
        state["python_version"],
        tuple(int(value) for value in state["python_state"].tolist()),
        state["python_gauss"],
    ))
    np.random.set_state((
        "MT19937", state["numpy_keys"].cpu().numpy().astype(np.uint32), state["numpy_position"],
        state["numpy_has_gauss"], state["numpy_cached_gaussian"],
    ))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
        else:  # the states cannot be matched to devices; training draws its random numbers on the CPU
            print(f"The checkpoint holds CUDA random states for {len(state['cuda'])} devices and this machine "
                  f"has {torch.cuda.device_count()}; the CUDA states are not restored.", flush=True)


def _save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    """Write to a temporary file and move it into place, so a crash never leaves half a checkpoint."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _pending(path: Path) -> Path:
    return path.with_name(path.name + ".pending")


def _log_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _rewrite_log(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _without_paths(config: dict[str, Any]) -> dict[str, Any]:
    """A configuration without the folders it reads from and writes to: moving them keeps the protocol."""
    protocol = copy.deepcopy(config)
    for section in ("data", "output"):
        if isinstance(protocol.get(section), dict):
            protocol[section].pop("directory", None)
    return protocol


def _data_record(config: dict[str, Any], data_root: Path, allow_unverified: bool) -> dict[str, Any]:
    """SHA-256 of the training and validation files, checked against their data manifest."""
    digests = {split: sha256_file(data_root / f"{split}.pt") for split in DATA_SPLITS}
    if check_data(config, data_root, digests):
        return {"sha256": digests, "verified": True}
    if not allow_unverified:
        raise RuntimeError(
            f"{data_root} has no manifest.json, so the training data cannot be checked against their recorded "
            "SHA-256. Regenerate them with scripts/generate_data.py, or pass --allow-unverified-data to train "
            "on them without that check."
        )
    print(f"{data_root} has no manifest.json; training on unverified data as requested. The run records "
          "their SHA-256 and that they were not verified.", flush=True)
    return {"sha256": digests, "verified": False}


def _identity(payload: dict[str, Any]) -> tuple:
    """What makes two checkpoints parts of the same run."""
    return (payload.get("seed"), payload.get("problem"), payload.get("training_intervention", "learned"),
            _without_paths(payload.get("config") or {}))


def _best_record(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    return {"epoch": int(payload["epoch"]), "sha256": sha256_file(path),
            "validation_large": payload["validation_large"],
            "validation_mixed_l2": float(payload["validation_mixed_l2"])}


def _check_best_checkpoints(
    best_paths: dict[str, Path], resume: dict[str, Any], start_epoch: int, log_rows: list[dict[str, str]],
) -> tuple[dict[str, dict | None], list[tuple[Path, Path | None]], list[str]]:
    """Check that the best checkpoints are the ones this run selected, before any file is changed.

    Returns the best-checkpoint records, the pending files to move into place (or remove, when the
    target is None) and notes on what could not be checked.
    """
    records: dict[str, dict | None] = {}
    moves: list[tuple[Path, Path | None]] = []
    notes: list[str] = []
    recorded = resume.get("best_checkpoints")
    for selection, path in best_paths.items():
        pending = _pending(path)
        if recorded is not None:
            record = recorded.get(selection)
            if record is None:  # nothing selected yet, as before the first validation
                if path.exists():
                    raise RuntimeError(
                        f"{path} exists, but this run had selected no {selection} checkpoint by epoch "
                        f"{start_epoch}; it belongs to another run. Move it to another directory."
                    )
                if pending.exists():
                    moves.append((pending, None))
            elif path.exists() and sha256_file(path) == record["sha256"]:
                if pending.exists():  # from an epoch after the latest checkpoint, which is run again
                    moves.append((pending, None))
            elif pending.exists() and sha256_file(pending) == record["sha256"]:
                moves.append((pending, path))  # saved by the epoch of the latest checkpoint
            else:
                raise RuntimeError(
                    f"The {path.name} that this run selected at epoch {record['epoch']} is missing or has been "
                    "replaced. Restore it, or move the run aside and train it again; resuming would select "
                    "from the remaining epochs only."
                )
            records[selection] = record
            continue
        # A latest checkpoint from an earlier version records no best checkpoints: check what can be checked.
        candidate = path if path.exists() else None
        if pending.exists():
            if int(load_tensor_file(pending, map_location="cpu")["epoch"]) == start_epoch:
                moves.append((pending, path))
                candidate = pending
            else:
                moves.append((pending, None))
        records[selection] = None
        if candidate is not None:
            payload = load_tensor_file(candidate, map_location="cpu")
            if payload.get("selection", selection) != selection:  # files of the first version record no role
                raise RuntimeError(
                    f"{candidate} is a {payload['selection']} checkpoint, not a {selection} checkpoint. "
                    "Put the run's own file back, or move the run aside."
                )
            if _identity(payload) != _identity(resume) or int(payload["epoch"]) > start_epoch:
                raise RuntimeError(
                    f"{candidate} is not a checkpoint of this run (seed, problem, intervention, configuration "
                    "or epoch differ). Move it to another directory."
                )
            records[selection] = _best_record(candidate, payload)
    if recorded is None:
        validated = [row for row in log_rows if row["val_failures"] not in ("inf", "")]
        if validated and records["best_large_step"] is None:
            raise RuntimeError(
                f"The log records validated epochs up to {start_epoch}, but {best_paths['best_large_step'].name} "
                "is missing. Restore it, or move the run aside and train it again."
            )
        notes.append(
            "The latest checkpoint comes from an earlier version and records neither its best checkpoints nor "
            "its data: the best checkpoints were checked for the run's seed, problem, intervention, configuration, "
            "epoch and, where recorded, role, and the data against their manifest only."
        )
    return records, moves, notes


def train(
    config: dict[str, Any], config_path: Path, seed: int, device: torch.device,
    output_dir: Path, intervention: str = "learned", allow_unverified_data: bool = False,
) -> None:
    latest_path = output_dir / "checkpoint_latest.pt"
    best_paths = {selection: output_dir / name for selection, name in BEST_CHECKPOINTS.items()}
    if not latest_path.exists():
        # Without a latest checkpoint a run starts from initialization and would overwrite these files.
        found = [path.name for path in best_paths.values() if path.exists()]
        if found:
            raise RuntimeError(
                f"{output_dir} holds {' and '.join(found)} but no checkpoint_latest.pt, so these are not "
                "a run that can be resumed: they may be released checkpoints or the results of another run. "
                "Move them to another directory before training here; training would overwrite them."
            )
    seed_everything(seed, deterministic=bool(config["training"].get("deterministic", False)))
    problem = config["problem"]
    data_root = resolve_path(config_path, config["data"]["directory"]) / problem
    data = _data_record(config, data_root, allow_unverified_data)
    train_data = TrajectoryDataset(data_root / "train.pt")
    val_data = TrajectoryDataset(data_root / "validation.pt")
    training = config["training"]
    batch_size = int(training["batch_size"])
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = build_model(problem, config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"])
    )
    epochs = int(training["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(training["minimum_learning_rate"])
    )
    log_path = output_dir / "training.csv"
    records: dict[str, dict | None] = {selection: None for selection in BEST_CHECKPOINTS}
    best_large = (math.inf, math.inf)
    best_mixed = math.inf
    skipped = 0
    start_epoch = 0
    if latest_path.exists():
        # Every check comes before any file of the run is changed.
        resume = load_tensor_file(latest_path, map_location=device)
        if resume.get("selection", "latest") != "latest":  # the first version recorded no role
            raise RuntimeError(
                f"{latest_path} holds a {resume['selection']} checkpoint, not the run's latest checkpoint. "
                "Put the run's own checkpoint_latest.pt back, or move the run aside."
            )
        if (resume.get("seed") != seed or resume.get("problem") != problem
                or resume.get("training_intervention", "learned") != intervention):
            raise ValueError(f"Checkpoint identity mismatch: {latest_path}")
        if _without_paths(resume.get("config") or {}) != _without_paths(config):
            raise ValueError(
                f"Checkpoint protocol mismatch: {latest_path}. "
                "Move the prior run aside; do not resume it under a changed configuration."
            )
        recorded_data = resume.get("data_sha256")
        if recorded_data is not None and recorded_data != data["sha256"]:
            changed = [split for split in DATA_SPLITS if recorded_data.get(split) != data["sha256"][split]]
            raise RuntimeError(
                f"The {' and '.join(changed)} data differ from those this run was trained on ({latest_path}). "
                "Restore those data, or move the run aside and train it again."
            )
        start_epoch = int(resume["epoch"])
        rows = _log_rows(log_path)
        logged = [row for row in rows if int(row["epoch"]) <= start_epoch]
        records, moves, notes = _check_best_checkpoints(best_paths, resume, start_epoch, logged)
        if [int(row["epoch"]) for row in logged] != list(range(1, start_epoch + 1)):
            message = f"{log_path} does not hold exactly one row for each of the epochs 1 to {start_epoch}"
            if resume.get("best_checkpoints") is not None:  # a run of this version writes every row
                raise RuntimeError(message + ". Restore it, or move the run aside and train it again.")
            notes.append(message + "; the log of a run started by an earlier version is kept as it is.")
        if start_epoch >= epochs:
            missing = [] if records["best_large_step"] is not None else [best_paths["best_large_step"].name]
            if not logged or int(logged[-1]["epoch"]) != start_epoch:
                missing.append(f"the {log_path.name} row of epoch {start_epoch}")
            if missing:
                raise RuntimeError(
                    f"{latest_path} records a finished run, but {' and '.join(missing)} is missing. "
                    "Move the run aside and train it again."
                )
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if "scheduler" in resume:
            scheduler.load_state_dict(resume["scheduler"])
        for note in notes:
            print(note, flush=True)
        for source, target in moves:
            if target is None:
                source.unlink()
            else:
                os.replace(source, target)
        if start_epoch >= epochs:
            print(f"Already complete: {latest_path} ({start_epoch}/{epochs})", flush=True)
            return
        if len(logged) != len(rows):  # rows of an epoch whose latest checkpoint was not saved
            _rewrite_log(log_path, logged)
        if records["best_large_step"] is not None:
            metric = records["best_large_step"]["validation_large"]
            best_large = (metric["failures"], metric["median_l2"])
        if records["best_mixed"] is not None:
            best_mixed = float(records["best_mixed"]["validation_mixed_l2"])
        if "skipped" in resume:
            skipped = int(resume["skipped"])
        else:
            row = next((row for row in logged if int(row["epoch"]) == start_epoch), None)
            skipped = int(row["skipped"]) if row else 0
            print(f"{latest_path} has no skipped count; "
                  + (f"continuing from {skipped} in {log_path.name}." if row else "counting again from 0."), flush=True)
        if "rng_state" in resume:
            restore_rng_state(resume["rng_state"])
        else:
            # Without the saved state, reseeding with the run's seed would repeat the first epochs' draws.
            derived = int(hashlib.sha256(f"{seed}:{start_epoch}".encode()).hexdigest()[:8], 16)
            seed_everything(derived, deterministic=bool(training.get("deterministic", False)))
            print(f"{latest_path} has no random state; the resumed run draws a new sequence "
                  f"(seed {derived}, from seed {seed} and epoch {start_epoch}).", flush=True)
    else:
        for path in best_paths.values():  # left by a first epoch that did not finish
            _pending(path).unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "runtime.json", {
        **runtime_manifest(), "seed": seed, "problem": problem, "training_intervention": intervention,
        "data_sha256": data["sha256"], "data_verified": data["verified"],
    })
    new_log = not log_path.exists() or start_epoch == 0
    mode = "w" if new_log else "a"
    with log_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if new_log:
            writer.writeheader()
        for epoch in range(start_epoch, epochs):
            model.train()
            rollout = _rollout_curriculum(epoch, epochs, int(training["rollout_min"]), int(training["rollout_max"]))
            total = 0.0
            updates = 0
            iterator = iter(train_loader)
            for _ in range(int(training["iterations_per_epoch"])):
                try:
                    raw = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    raw = next(iterator)
                batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in raw.items()}
                allowed = [stride for stride in training["strides"] if rollout * int(stride) <= batch["states"].shape[1] - 1]
                stride = int(allowed[int(torch.randint(0, len(allowed), (1,)))])
                optimizer.zero_grad(set_to_none=True)
                loss = rollout_loss(
                    problem, model, batch, stride, rollout,
                    float(training["gradient_weight"]), intervention=intervention,
                    component_scales=training.get("component_scales"),
                )
                if not torch.isfinite(loss) or float(loss.detach()) > float(training.get("maximum_loss", 1.0e6)):
                    skipped += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
                optimizer.step()
                total += float(loss.detach())
                updates += 1
            scheduler.step()
            model.eval()
            validate_now = (epoch + 1) % int(training.get("validation_interval", 1)) == 0 or epoch + 1 == epochs
            if validate_now:
                large = validation_metrics(
                    problem, model, val_loader, int(training["validation_stride"]),
                    int(training["validation_steps"]), device, intervention=intervention,
                    component_scales=training.get("component_scales"),
                )
                mixed_l2 = 0.0
                for stride in training["strides"]:
                    steps = min(int(training["validation_steps"]), (val_data.states.shape[1] - 1) // int(stride))
                    mixed_l2 += validation_metrics(
                        problem, model, val_loader, int(stride), steps, device,
                        intervention=intervention,
                        component_scales=training.get("component_scales"),
                    )["median_l2"]
                mixed_l2 /= len(training["strides"])
            else:
                large = {"failures": math.inf, "samples": len(val_data), "median_l2": math.inf}
                mixed_l2 = math.inf
            payload = {
                "epoch": epoch + 1, "seed": seed, "problem": problem, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "config": config,
                "training_intervention": intervention,
                "validation_large": large, "validation_mixed_l2": mixed_l2,
                "skipped": skipped, "rng_state": capture_rng_state(),
                "data_sha256": data["sha256"], "data_verified": data["verified"],
            }
            # Model selection: fewest validation failures, then the lowest median validation L2.
            # A new best checkpoint waits under a temporary name until the latest checkpoint records
            # its epoch and SHA-256, so a crash never leaves a best checkpoint from an epoch that is
            # run again, and a resume can tell the run's own best checkpoints from any other file.
            large_key = (large["failures"], large["median_l2"])
            if large_key < best_large:
                best_large = large_key
                pending = _pending(best_paths["best_large_step"])
                _save_checkpoint({**payload, "selection": "best_large_step"}, pending)
                records["best_large_step"] = _best_record(pending, payload)
            if mixed_l2 < best_mixed:
                best_mixed = mixed_l2
                pending = _pending(best_paths["best_mixed"])
                _save_checkpoint({**payload, "selection": "best_mixed"}, pending)
                records["best_mixed"] = _best_record(pending, payload)
            row = {
                "epoch": epoch + 1, "rollout": rollout, "loss": total / max(updates, 1),
                "val_failures": large["failures"], "val_l2": large["median_l2"],
                "lr": scheduler.get_last_lr()[0], "skipped": skipped,
            }
            writer.writerow(row)
            handle.flush()
            _save_checkpoint({**payload, "selection": "latest", "best_checkpoints": copy.deepcopy(records)}, latest_path)
            for path in best_paths.values():
                if _pending(path).exists():
                    os.replace(_pending(path), path)
            print(row, flush=True)
