# Linking State Transport to Shock Motion

**How do surrounding states reach a shock and change its motion?**

We study rarefaction–shock interactions in the one-dimensional inviscid Burgers
equation using a conservative learned flux. The analysis connects incoming
states, information aggregation, and shock trajectories.

[Research webpage](https://jinyoung-jeong.github.io/attention-shock-capturing/) | [Study data](study/README.md) | [Find reproduction code](#reproduce) | [Study-to-code map](docs/RESEARCH_OVERVIEW.md#study-to-code-map) | [Released results](results/INDEX.md)

![Rarefaction arrival, adjacent states, shock speed, and departure from the initial trajectory. Blue learned-flux curves are compared with black reference curves.](docs/assets/figure-02.svg)

*A rarefaction reaches the shock, changes its adjacent states, and changes its
speed. Figure 2 of “Linking State Transport to Shock Motion Using a Conservative
Learned Flux”; the curves compare the learned calculation with the reference.*

## What the study finds

| Question | Finding and limit |
|---|---|
| What links transported states to shock motion? | In representative Case 9 at target Courant number 1.6, baseline shock travel is 3.56904 cells versus 3.52676 cells from the adjacent-state integral, a 1.18% consistency gap. |
| What do attention weights reveal? | They describe selection among candidate inputs. They are not each cell's signed contribution to the flux or proof of an accurate physical response. |
| Does the state integral explain small intervention effects? | Signs agree in 50/70 accepted comparisons with the selected-profile extraction and 46/70 with the two-affine extraction. Agreement is incomplete. |

**Scope:** a frozen model studied at specified grids and time steps. Convergence
under refinement and general stability are not established. The conservative
update alone does not establish accurate state transport or shock trajectories.

## Reproduce

Choose the checkpoint and protocol before running an experiment.

| Your goal | Start here |
|---|---|
| Check the shock-motion results | [Study data and commands](study/README.md) |
| Check the installation on CPU | [Install](#installation), then `python scripts/smoke_test.py` |
| Inspect the original frozen 1D model | [Frozen-checkpoint diagnostic](docs/REPRODUCIBILITY.md#attention-and-physical-diagnostics) and [checkpoint definitions](checkpoints/README.md) |
| Evaluate the separately trained three-seed models | [Evaluation guide](docs/REPRODUCIBILITY.md) and [release downloads](docs/RELEASE_ASSETS.md) |
| Find CSVs and the implementation | [Result index](results/INDEX.md), [model and numerics](src/transport_attention_fv), [experiment scripts](scripts) |

### Reproduce the interaction study

Use a complete copy of this tree. With Python 3.10+ and NumPy installed, run
the following command from its root. It checks the SHA-256 manifest, regenerates
the reference solutions and checks the stored measurements without loading
a neural checkpoint.

```sh
python -I -B study/verify.py
```

Start with the [figure and table index](study/README.md). The interaction data
include 36 histories, both accepted and rejected calibration windows, the two
front measurements, matched response probes, and numerical diagnostics. The
[Table XX precision note](study/response/README.md) records a difference of one
unit in the last printed decimal. The optional [model replay](study/history/README.md)
and [selected-front refit](study/metrology/README.md) start earlier in the calculation.
The archived v0.1.0 benchmark is a separate protocol.

### Installation

```bash
git clone https://github.com/Jinyoung-Jeong/attention-shock-capturing.git
cd attention-shock-capturing
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/smoke_test.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.
The package requires Python 3.10+ and PyTorch 2.14+ (below 3); use a compatible
CUDA build for GPU runs. See the [recorded environment](environment/EXPERIMENT_ENVIRONMENT.md).
The CPU smoke check uses included samples, requires no retraining, and checks
finite predictions and conservation; it does not establish full-study accuracy.

## Repository map

| Path | Contents |
|---|---|
| [`study/`](study/README.md) | Interaction data, calibration, motion, response and benchmark checks |
| [`src/transport_attention_fv/`](src/transport_attention_fv) | Model, equations, finite-volume update, training and evaluation |
| [`scripts/`](scripts) and [`configs/`](configs) | Executable experiments and production/smoke configurations |
| [`data/samples/`](data/samples) and [`checkpoints/samples/`](checkpoints/samples) | Small verification samples and inference checkpoints |
| [`results/`](results) | Machine-readable results from the existing release |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Evaluation, diagnostics, reference checks and retraining |
| [`docs/RESEARCH_OVERVIEW.md`](docs/RESEARCH_OVERVIEW.md) | Current study, evidence boundaries and release coverage |

## Earlier benchmark and citation

This repository was originally released for **Attention Is All You Need (to
Avoid Spurious Oscillations)**. Its 1D Burgers, directional 2D scalar Burgers,
and 1D shallow-water benchmarks remain available, with their original
[overview](docs/LEGACY_OVERVIEW.md), [protocol](docs/EXPERIMENT_PROTOCOL.md),
[results](results/INDEX.md), and [software citation metadata](CITATION.cff).
The three-seed benchmark and the frozen-model interaction study are distinct
protocols; their checkpoints and reported results are not interchangeable.

Authors: Jinyoung Jeong, Joseph B. Choi, Xinlun Cheng, H. S. Udaykumar,
Sanghun Choi, and Stephen S. Baek.

Source code: [MIT License](LICENSE). The software license is separate from the
publication license. Manuscripts and reviewer correspondence are not part of
this archive.
