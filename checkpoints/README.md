# Checkpoints

`samples/` contains two inference checkpoints:

| File | Purpose |
|---|---|
| `burgers_1d_frozen_paper.pt` | Original fixed 1D model, converted to the public format; the frozen model of the interaction study |
| `burgers_1d_seed_2027.pt` | One of the 1D Burgers models trained from initialization (seed 2027, Appendix B.3) |

The smoke test uses both. The frozen model and the separately trained models
follow different protocols; do not interchange their results. The replay of
the interaction study is in [`study/history`](../study/history/README.md#optional-model-replay).

Checkpoints include weights and public metadata, but no optimizer state or
machine-specific paths. They support inference; train from scratch to reproduce
training rather than resume the original optimizer state.

The other trained models of Appendices B.3 and G are attached to release v0.1.0;
see [release assets](../docs/RELEASE_ASSETS.md).
