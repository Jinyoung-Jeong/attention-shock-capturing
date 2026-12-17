# From rarefaction arrival to shock motion

Use the 12 physical conditions in Table I with three target Courant numbers each. Indices are zero-based. Each archive includes six trajectories that share an initial state and time grid. The reference solves the periodic inviscid Burgers problem for that initial profile. The 36 archives contain 216 trajectory attempts. This count is unrelated to the 216 local perturbation conditions in Appendix D.6.

## Check the archived data

From the checkout root, run these commands with Python and NumPy. No weights or installation of the model package are needed.

```sh
python -I -B study/history/check_history.py
python -I -B study/history/check_inputs.py
python -I -B study/history/check_inputs.py --export figure7.csv
```

The first check verifies [36 SHA-256 digests](COMPLETE.json), rebuilds the initial field, time grid and reference cell averages using the periodic Hopf–Lax formula, then compares completion masks, mean drift and final normalized RMS errors with [rollouts.csv](rollouts.csv). Case 5, target 1.6, zero context first fails at index 20. All 36 unmodified trajectories complete. A completed calculation can still have large errors.

The second check reconstructs the 512 random fields of the weight diagnostics (Fig. 3) from seed 42 onward, keeps a maximum initial speed of at least 0.3 and compares the first 256 with [the fixed ensemble](../benchmarks/ensemble_L1_original_fields.npz). Figure 7 shows the first three of these 512 fields, the saved validation set of Appendix B.2; they are not samples of the validation split of the released 1D datasets. The optional CSV records their sample coordinates and heights. These examples illustrate the generation rule. The original online training sample identities and initial random state are unavailable. The fixed ensemble also served in development.

## Read one archive

```python
import numpy as np
with np.load("study/history/case9_cfl1.6.npz", allow_pickle=False) as d:
    t = d["times"]
    reference = d["reference"]
    baseline = d["states"][:, 0, :]
    print(t[-1], baseline.shape, np.mean(abs(baseline[-1] - reference[-1])))
```

| Array | Axes or meaning |
|---|---|
| `initial`, `times` | 256 initial cell averages, then time points 0 through S |
| `reference` | Time point × cell. Analytical reference cell averages |
| `states`, `alive` | Time point × arm × cell, and time point × arm. Failed trajectories remain masked |
| `lam`, `target_cfl` | Actual Δt/Δx and nominal Courant number. The step count rounds up to a multiple of four |
| `realized_cfl` | Step × arm. Δt/Δx times the maximum absolute velocity at the start of each step |
| `weights` | Step × arm × three faces near the analytical front × six candidates × four heads. Diagnostic coordinates use the reference position. That position does not enter the update |

The step-averaged face flux at index i lies between cells i and i+1. The update uses its difference with the previous face multiplied by Δt/Δx. In [MODEL.json](MODEL.json), `paper_fixed` identifies the source checkpoint. The public checkpoint has converted keys. Other historical model hashes in that record identify separate controls.

| Arm index | Operation |
|---|---|
| 0 | Frozen learned flux, unmodified |
| 1 | All six candidate weights equal 1/6 in each head |
| 2 | Set the context to zero. Stored weights describe the unused attention path |
| 3 | Hold the initial attention weights fixed, with values and queries from each new state |
| 4, 5 | Supply 0.75 or 1.25 times Δt/Δx to the model while keeping the update schedule fixed |

## Optional model replay

With the [model dependencies](../../pyproject.toml) installed, [replay.py](replay.py) uses the shared source tree and the converted original checkpoint. The default is Case 9 at target 1.6. The second command covers all cases. The six-arm update uses CPU float64. The code reads the historical states only for comparison. It compares the live masks exactly, relative state errors scaled by max(1, |u|), and absolute weight errors on the stored faces. The 10⁻⁷ regression tolerances are software checks. They do not set any measurement gate in the article.

```sh
python -I -B study/history/replay.py
python -I -B study/history/replay.py --all
```

Replay is a separate diagnostic. The default data audit makes no claim about matching a new inference run, retraining or reconstructing the historical hardware environment.
