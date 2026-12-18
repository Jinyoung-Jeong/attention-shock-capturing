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

checks the SHA-256 of every file listed in `MANIFEST.sha256` and recomputes
the tables and the inputs of the data figures from the stored records, without
loading a model.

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

Each control is its run's validation-selected checkpoint,
`checkpoint_best_large_step.pt`: the epoch with the fewest validation failures
and, among those, the lowest median validation L2 error.
[`selection.csv`](../study/response/controls/selection.csv) lists the selected
epochs. In seven of the nine runs the selected epoch precedes the last of the
200 epochs; the MLPs were selected at epochs 60–70. The two repeated
realizations of Appendix G.5 (seeds 2027 and 2028) are separate runs, analysed
at their terminal checkpoints; they are not these controls, although their
seeds coincide with two of them.

The checkpoints and the 1D Burgers data are attached to the
[v0.1.0 release](https://github.com/Jinyoung-Jeong/attention-shock-capturing/releases/tag/v0.1.0);
see [release assets](RELEASE_ASSETS.md), which extracts the checkpoints into a
folder of their own. To train the models again, extract or generate the data,
then train each model:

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

Both scripts check existing data against the SHA-256 recorded in their
manifest and that the manifest's problem and data settings, apart from the
folder, match the configuration. Without a manifest, training stops unless
`--allow-unverified-data` is given, and the run then records that its data were
not verified. Every checkpoint records its role (`selection`) and the SHA-256
of the training and validation data, and the latest checkpoint records the
epoch, score and SHA-256 of each best checkpoint. A run started with v0.3.2 or
later therefore resumes from `checkpoint_latest.pt`, random-number state
included, only with the same data, its own best checkpoints in their places and
one log row for each completed epoch; data or runs that were only moved resume
as before. Training does not start in a folder that holds best checkpoints
without a latest one, such as released checkpoints.

Checkpoints from v0.3.1 restore their saved random states and skipped-iteration
counts but lack the data and best-checkpoint hashes introduced in v0.3.2: their
best checkpoints are checked for the run's seed, problem, intervention,
configuration, epoch and recorded role, and their data against the manifest
only. Only checkpoints without a saved random state, from versions before
v0.3.1, start a new sequence derived from the run seed and epoch. On a GPU,
results can also vary with the device and its numerical kernels.

Tables XX and XXI are checked from the archived records of the control
rollouts. `study/response/replay_controls.py` rolls the released controls out
again from `reported_checkpoints.zip`: it reproduces the Full and
trained-Uniform final-field errors closely, while the ordered-stencil MLP
rollouts amplify rounding differences between CPU math libraries. The
[response guide](../study/response/README.md#rolling-the-controls-out-again)
gives the command and the measured spread.
