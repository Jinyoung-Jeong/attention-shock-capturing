from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import TrajectoryDataset, check_existing_split
from .models import build_model
from .numerics import conservative_update_1d, conservative_update_2d
from .utils import load_tensor_file, resolve_path, runtime_manifest, save_json, seed_everything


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
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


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


def _check_training_data(data_root: Path) -> None:
    """Refuse training or validation data whose bytes differ from the SHA-256 in the data manifest."""
    manifest_path = data_root / "manifest.json"
    if not manifest_path.exists():
        print(f"{data_root} has no manifest.json; the training data are used without a SHA-256 check.", flush=True)
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        check_existing_split(data_root / f"{split}.pt", split, manifest)


def train(
    config: dict[str, Any], config_path: Path, seed: int, device: torch.device,
    output_dir: Path, intervention: str = "learned",
) -> None:
    latest_path = output_dir / "checkpoint_latest.pt"
    if not latest_path.exists():
        # Without a latest checkpoint a run starts from initialization and would overwrite these files.
        found = [name for name in BEST_CHECKPOINTS.values() if (output_dir / name).exists()]
        if found:
            raise RuntimeError(
                f"{output_dir} holds {' and '.join(found)} but no checkpoint_latest.pt, so these are not "
                "a run that can be resumed: they may be released checkpoints or the results of another run. "
                "Move them to another directory before training here; training would overwrite them."
            )
    seed_everything(seed, deterministic=bool(config["training"].get("deterministic", False)))
    problem = config["problem"]
    data_root = resolve_path(config_path, config["data"]["directory"]) / problem
    _check_training_data(data_root)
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
    best_paths = {selection: output_dir / name for selection, name in BEST_CHECKPOINTS.items()}
    best_large = (math.inf, math.inf)
    best_mixed = math.inf
    skipped = 0
    start_epoch = 0
    if latest_path.exists():
        resume = load_tensor_file(latest_path, map_location=device)
        if (resume.get("seed") != seed or resume.get("problem") != problem
                or resume.get("training_intervention", "learned") != intervention):
            raise ValueError(f"Checkpoint identity mismatch: {latest_path}")
        if resume.get("config") != config:
            raise ValueError(
                f"Checkpoint protocol mismatch: {latest_path}. "
                "Move the prior run aside; do not resume it under a changed configuration."
            )
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if "scheduler" in resume:
            scheduler.load_state_dict(resume["scheduler"])
        start_epoch = int(resume["epoch"])
        for path in best_paths.values():
            pending = _pending(path)
            if pending.exists():
                # Saved by the epoch of the latest checkpoint: keep it. Saved by a later epoch,
                # which did not finish: discard it, because that epoch is run again.
                if int(load_tensor_file(pending, map_location="cpu")["epoch"]) == start_epoch:
                    os.replace(pending, path)
                else:
                    pending.unlink()
        rows = _log_rows(log_path)
        logged = [row for row in rows if int(row["epoch"]) <= start_epoch]
        if start_epoch >= epochs:
            missing = [] if best_paths["best_large_step"].exists() else [best_paths["best_large_step"].name]
            if not logged or int(logged[-1]["epoch"]) != start_epoch:
                missing.append(f"the {log_path.name} row of epoch {start_epoch}")
            if missing:
                raise RuntimeError(
                    f"{latest_path} records a finished run, but {' and '.join(missing)} is missing. "
                    "Move the run aside and train it again."
                )
            print(f"Already complete: {latest_path} ({start_epoch}/{epochs})", flush=True)
            return
        if len(logged) != len(rows):  # rows of an epoch whose latest checkpoint was not saved
            _rewrite_log(log_path, logged)
        if best_paths["best_large_step"].exists():
            prior = load_tensor_file(best_paths["best_large_step"], map_location="cpu")
            metric = prior["validation_large"]
            best_large = (metric["failures"], metric["median_l2"])
        if best_paths["best_mixed"].exists():
            prior = load_tensor_file(best_paths["best_mixed"], map_location="cpu")
            best_mixed = float(prior["validation_mixed_l2"])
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
            }
            # Model selection: fewest validation failures, then the lowest median validation L2.
            # A new best checkpoint waits under a temporary name until the latest checkpoint records
            # its epoch, so a crash never leaves a best checkpoint from an epoch that is run again.
            large_key = (large["failures"], large["median_l2"])
            if large_key < best_large:
                best_large = large_key
                _save_checkpoint({**payload, "selection": "best_large_step"}, _pending(best_paths["best_large_step"]))
            if mixed_l2 < best_mixed:
                best_mixed = mixed_l2
                _save_checkpoint({**payload, "selection": "best_mixed"}, _pending(best_paths["best_mixed"]))
            row = {
                "epoch": epoch + 1, "rollout": rollout, "loss": total / max(updates, 1),
                "val_failures": large["failures"], "val_l2": large["median_l2"],
                "lr": scheduler.get_last_lr()[0], "skipped": skipped,
            }
            writer.writerow(row)
            handle.flush()
            _save_checkpoint({**payload, "selection": "latest"}, latest_path)
            for path in best_paths.values():
                if _pending(path).exists():
                    os.replace(_pending(path), path)
            print(row, flush=True)
