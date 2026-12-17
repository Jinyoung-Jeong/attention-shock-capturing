from __future__ import annotations

from pathlib import Path

import torch
import yaml

from transport_attention_fv.models import build_model
from transport_attention_fv.training import advance_model
from transport_attention_fv.utils import load_tensor_file


ROOT = Path(__file__).resolve().parents[1]
# The frozen model of the interaction study and one separately trained 1D model.
CHECKPOINTS = ("burgers_1d_frozen_paper", "burgers_1d_seed_2027")


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_checkpoint(name: str) -> None:
    config = _load_yaml(ROOT / "configs" / "production" / "burgers_1d.yaml")
    sample = load_tensor_file(ROOT / "data" / "samples" / "burgers_1d.pt", map_location="cpu")
    checkpoint = load_tensor_file(ROOT / "checkpoints" / "samples" / f"{name}.pt", map_location="cpu")

    model = build_model("burgers_1d", config["model"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    state = sample["states"][:, 0]
    with torch.no_grad():
        prediction = advance_model("burgers_1d", model, state, sample["dt_base"], {})

    if not torch.isfinite(prediction).all():
        raise RuntimeError(f"{name}: non-finite prediction")
    conservation_error = float((prediction.sum(dim=-1) - state.sum(dim=-1)).abs().max())
    if conservation_error > 1.0e-4:
        raise RuntimeError(f"{name}: total-sum conservation error {conservation_error:.3e}")
    l2 = float(torch.sqrt(torch.mean((prediction - sample["states"][:, 1]) ** 2)))
    print(f"{name}: OK (one-step L2={l2:.6e}, conservation={conservation_error:.3e})")


def main() -> None:
    for name in CHECKPOINTS:
        run_checkpoint(name)
    print("smoke test: PASS")


if __name__ == "__main__":
    main()
