# Reproduction guide

This guide covers the rarefaction–shock interaction study. Run the commands
from the repository root after [installation](../README.md#installation). They
work in Bash and PowerShell. GPU examples use `cuda:0`; replace it with `cpu`
if needed.

## 1. Check the stored data

Follow the [study index](../study/README.md). With NumPy installed,

```text
python -I -B study/verify.py
```

checks the SHA-256 of every file and recomputes the tables and the inputs of
the data figures from the stored records, without loading a model.

## 2. Rerun the frozen model

```text
python -I -B study/history/replay.py --all
```

recomputes the 36 histories on the CPU with the original frozen checkpoint,
[`burgers_1d_frozen_paper.pt`](../checkpoints/samples/burgers_1d_frozen_paper.pt),
and compares them with the stored states and attention weights. The
[history guide](../study/history/README.md#optional-model-replay) explains the
comparison.

## 3. Check the installed package

```text
python scripts/smoke_test.py
python -m pytest
```

The smoke test advances the 1D sample trajectory by one step with the frozen
model and with the full-attention control of seed 2027, and checks finite
outputs and conservation.

## 4. Trained models (Appendices B.3 and G)

Appendix B.3 trains three architectures from initialization with seeds
2027–2029 under the nominal protocol of Appendix B.2: full attention, uniform
aggregation and an ordered-stencil MLP. Appendix G.4 compares them. The frozen
model and these controls follow different protocols; do not mix their results.

The checkpoints and the 1D Burgers data are attached to the
[v0.1.0 release](https://github.com/Jinyoung-Jeong/attention-shock-capturing/releases/tag/v0.1.0);
see [release assets](RELEASE_ASSETS.md). To train the models again, extract or
generate the data, then train each model:

```text
python scripts/generate_data.py --config configs/production/burgers_1d.yaml --device cuda:0
python scripts/train.py --config configs/production/burgers_1d.yaml --seed 2027 --device cuda:0
python scripts/train.py --config configs/production/burgers_1d.yaml --seed 2027 --device cuda:0 --variant uniform
python scripts/train.py --config configs/production/burgers_1d_stencil_mlp.yaml --seed 2027 --device cuda:0
```

Repeat with seeds 2028 and 2029. Datasets are written below
`artifacts/production/data/`, the full-attention and uniform-aggregation models
below `artifacts/production/runs/` and the MLPs below
`artifacts/production/control_runs/`. The original model's training seed and
draws were not recorded, so retraining gives new models, not the frozen one.
