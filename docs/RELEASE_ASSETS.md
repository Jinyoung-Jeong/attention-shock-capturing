# Release assets

The controls trained from initialization (Appendices B.3 and G.4) and the 1D
Burgers data used to train them are attached to the
[v0.1.0 release](https://github.com/Jinyoung-Jeong/attention-shock-capturing/releases/tag/v0.1.0).
The frozen model of the study is in
[`checkpoints/samples/`](../checkpoints/samples) and needs no download.

| Archive | Contents used by this study |
|---|---|
| `burgers_1d_data.zip` | 1D Burgers training, validation and test trajectories with their manifest |
| `reported_checkpoints.zip` | The nine 1D Burgers controls: full attention, uniform aggregation and ordered-stencil MLPs, seeds 2027–2029. The archive also holds a copy of the frozen model and checkpoints that this study does not use |
| `SHA256SUMS.txt` | SHA-256 of each archive |

## Verify and extract

Download the archives you need and `SHA256SUMS.txt` into one folder, then run
from the repository root:

```text
python scripts/prepare_release_assets.py --assets ../release_assets
python -m zipfile -e ../release_assets/burgers_1d_data.zip .
python -m zipfile -e ../release_assets/reported_checkpoints.zip ../released_checkpoints
```

The verifier checks the downloaded files against `SHA256SUMS.txt`; it does not
download missing archives. Data appear under `artifacts/production/data/`,
where training reads them; data generation and training check them against the
SHA-256 in their manifest. Extracting the data archive replaces data and a
manifest already in that folder, so extract it into a fresh copy if the folder
holds data of your own. Inside `../released_checkpoints`, the full-attention
controls are under `artifacts/production/runs/burgers_1d/`, the
uniform-aggregation controls in its `ablations/uniform/` folder and the MLPs
under `artifacts/production/control_runs/burgers_1d/`. These are the folders in
which training writes new runs, so keep the released checkpoints outside the
repository; training does not start in a folder that holds best checkpoints
without the run's own `checkpoint_latest.pt`.
`study/response/replay_controls.py` reads `reported_checkpoints.zip` directly,
without extraction.

The archives are released under [CC BY 4.0](../LICENSE-DATA.md). The checkpoint
archive contains inference weights and public metadata only; optimizer and
scheduler states are not included.
