"""Replay the frozen model, from the initial state and the prescribed schedule."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from check_history import ARMS, N, SCHEDULES, archives, check, front, schedule
from transport_attention_fv.models import BurgersFaceAttention1D
from transport_attention_fv.utils import load_tensor_file


def load_model():
    path = REPO / "checkpoints/samples/burgers_1d_frozen_paper.pt"
    expected = "7598c67456ad6070dbf7462fb56e438eedab2e3fa42ab50b329d4851afa85f4d"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Unexpected weights")
    saved = load_tensor_file(path)
    check(saved["selection"] == "frozen paper checkpoint", "Unexpected model")
    model = BurgersFaceAttention1D().double()
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


class Controls:
    """Preserve the feature construction of the shared public model."""

    def __init__(self, model):
        self.model = model
        self.initial_weights = None

    def observe(self, module, inputs, output):
        self.query = inputs[0]
        self.values = module.value(inputs[2]).reshape(len(ARMS), N, 6, 4, 8)

    def flux(self, state, lam):
        handle = self.model.attention.register_forward_hook(self.observe)
        try:
            baseline, weights = self.model(state, lam, return_attention=True)
        finally:
            handle.remove()
        if self.initial_weights is None:
            self.initial_weights = weights[3].clone()
        context = (self.values * weights.unsqueeze(-1)).sum(dim=-3)
        context[1] = (self.values[1] / 6).sum(dim=-3)
        context[2] = 0
        context[3] = (self.initial_weights.unsqueeze(-1) * self.values[3]).sum(dim=-3)
        features = torch.cat([context.flatten(-2), self.query], dim=-1)
        flux = self.model.attention.decoder(features).squeeze(-1)
        torch.testing.assert_close(flux[0], baseline[0], rtol=0, atol=1e-12)
        weights[1] = 1/6
        weights[3] = self.initial_weights
        for j, beta in ((4, 0.75), (5, 1.25)):
            value, w = self.model(state[j:j+1], lam*beta, return_attention=True)
            flux[j], weights[j] = value[0], w[0]
        return flux, weights


@torch.inference_mode()
def simulate(model, case, target):
    initial, times, lam = schedule(case, target)
    start = torch.from_numpy(initial)
    u = start.repeat(len(ARMS), 1)
    alive = torch.ones(len(ARMS), dtype=torch.bool)
    states, flags, local_weights = [u], [alive], []
    controls = Controls(model)
    for t in times[:-1]:
        # Invalid arms remain masked. Replace inputs only for safe batching.
        safe = torch.where(alive[:, None], u, start)
        flux, w = controls.flux(safe, lam)
        face = round(front(case, float(t))*N)-1
        local_weights.append(w[:, face-1:face+2].clone())
        u = safe - lam * (flux - flux.roll(1, dims=-1))
        alive = alive & torch.isfinite(u).all(-1) & (u.abs().amax(-1) <= 1e6)
        u[~alive] = float("nan")
        states.append(u)
        flags.append(alive)
    return tuple(torch.stack(x).numpy() for x in (states, flags, local_weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(12), default=9)
    parser.add_argument("--cfl", type=float, choices=SCHEDULES, default=1.6)
    parser.add_argument("--all", action="store_true", help="Replay 12 cases at three target CFLs.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = load_model()
    records = []
    for i, c, path in archives():
        if not args.all and (i, c) != (args.case, args.cfl):
            continue
        states, flags, weights = simulate(model, i, c)
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(flags, old["alive"], err_msg=path.name)
            error = np.abs(states-old["states"])
            scaled = error / np.maximum(1, np.abs(old["states"]))
            delta = np.abs(weights-old["weights"])
            record = (float(np.max(error[flags])), float(np.max(scaled[flags])),
                      float(np.max(delta[flags[:-1]])), int(flags[-1].sum()))
            check(np.isfinite(record).all(), path.name)
            check(np.array_equal(np.isfinite(states), np.broadcast_to(flags[:, :, None], states.shape)), path.name)
            records.append(record)
            print(f"{path.name}  max |du| {record[0]:.3g}  scaled {record[1]:.3g}  "
                  f"max |dw| {record[2]:.3g}  completed {record[3]}/6", flush=True)
    check(len(records) == (36 if args.all else 1), "History count")
    totals = np.array(records)
    print(f"Replayed {len(records)} histories with {int(totals[:, 3].sum())}/{6*len(records)} completed.")
    # Regression tolerances for this package only, separate from manuscript acceptance rules.
    check(totals[:,1].max() < 1e-7 and totals[:,2].max() < 1e-7,
          "Replay differs from stored arrays. Check per-case errors and runtime versions.")


if __name__ == "__main__":
    main()
