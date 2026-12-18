# Checkpoints

`samples/` contains two inference checkpoints:

| File | Purpose |
|---|---|
| `burgers_1d_frozen_paper.pt` | Original fixed 1D model, converted to the public format; the frozen model of this study |
| `burgers_1d_seed_2027.pt` | Full-attention control trained from initialization with seed 2027 (Appendices B.3 and G.4) |

The smoke test uses both. The frozen model and the controls trained from
initialization follow different protocols; do not interchange their results.
The replay of the 36 stored histories is in [`study/history`](../study/history/README.md#optional-model-replay).

Checkpoints include weights and public metadata, but no optimizer state or
machine-specific paths. They support inference; train from scratch to reproduce
training rather than resume the original optimizer state.

The other controls of Appendices B.3 and G.4 are attached to release v0.1.0;
see [release assets](../docs/RELEASE_ASSETS.md).
