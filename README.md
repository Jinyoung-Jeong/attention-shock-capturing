# Linking State Transport to Shock Motion Using a Conservative Learned Flux

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c.svg)](https://pytorch.org/)

**How does an incoming rarefaction change a shock's motion?** In the inviscid Burgers equation, a shock travels at the mean of the states immediately to its left and right. We follow those states with a frozen conservative learned flux, change how it weights neighboring cells, and test whether the resulting changes in the states explain the shift in the shock's trajectory.

[Quick start](#quick-start) · [Findings](#at-a-glance) · [Reproduce the paper](#reproduce-the-paper) · [Research page](https://jinyoung-jeong.github.io/attention-shock-capturing/)

<p align="center">
  <img src="docs/assets/interaction-case9.gif" width="900" alt="Rarefaction–shock interaction, Case 9 at target Courant number 1.6. Left: velocity near the shock for the exact entropy solution, the learned flux and the same model with uniform weights. Right: the fitted states on either side of the front and the front's departure from its initial straight path, against the exact solution.">
</p>

**A rarefaction reaches a shock.** After arrival (t/t<sub>a</sub> = 1), the state on the left of the front falls and the front drops behind its initial straight path. The learned flux (blue) follows the exact entropy solution (dashed). The same model with every attention weight set to 1/6 (orange) produces spurious oscillations to the left of the shock. Over t/t<sub>a</sub> = 1.25–2, the tracked front travels **3.569 cells**; integrating the mean of its fitted adjacent states gives **3.527 cells**, 1.2% less.
[Video](docs/assets/interaction-case9.mp4) · [About this example](docs/assets/README.md)

## At a glance

We follow 12 rarefaction–shock interactions of the inviscid Burgers equation on 256 periodic cells, at target Courant numbers 0.4, 0.8 and 1.6, with one frozen learned flux. The front position and the states on either side are fitted to the stored cell averages and compared with the exact entropy solution.

- **States set the motion.** At target Courant number 1.6, one arrival time after the rarefaction reaches the shock (t = 2t<sub>a</sub>), the learned left state has fallen by 25.1–33.7% of the initial jump (exact: 29.3%) and the right state has changed by at most 2.44% of it. Over each interaction's longest run of at least three accepted frames within 1.25 ≤ t/t<sub>a</sub> ≤ 2, the departure from constant-speed motion obtained by integrating the adjacent-state mean has the direction of the tracked departure in all 12 interactions at the same target.
- **Aggregation follows transport.** In the first update at nominal Courant number 1.6, the weighted upstream distance tracks the transport scale across 56,220 smooth interfaces of 512 separate random fields (r = 0.97, slope 0.95 through the origin). At compressive jumps the nearest upstream candidate receives 0.431 of the weight, against 0.242 in smooth regions.
- **A changed transport input changes the motion.** When only the transport input is changed (λ<sub>in</sub> = βλ, β = 0.75 or 1.25), every query, key, value and alignment feature that depends on this ratio changes, and with it the direct query-to-decoder path, while the update keeps λ; the comparison probes the complete learned flux, not the attention weights alone. The additional displacement of the front, measured over the longest run of at least three consecutive frames within 1.25 ≤ t/t<sub>a</sub> ≤ 2 in which both front extractions accept the baseline and the modified run, has the sign of the time integral of the change in the adjacent-state mean relative to the baseline in 50 of 70 accepted comparisons over the three targets with the selected-profile extraction (46/70 with the two-affine extraction).
- **Uniform weights add oscillations.** At target Courant number 1.6, uniform weights, which change only the aggregation, increase the normalized excess upward variation near the shock in all 12 interactions. Taking the median over 1.25 ≤ t/t<sub>a</sub> ≤ 2 within each interaction and then across the interactions, it rises from 0.026 to 0.277.
- **Trained controls.** Full-attention networks trained from initialization give smaller adjacent-state errors than trained uniform-weight networks in 34 of 35 case–seed conditions and than ordered-stencil MLPs in 33 of 35, at target 1.6 (each condition's median over the post-interaction frames accepted for all three models).
- **Weights are not flux responses.** None of 216 local-perturbation conditions (72 at each target Courant number) meets a 25% relative-error threshold for both the central and one-sided flux responses to a single-cell change; at target 1.6 the median relative error of the central response is 0.975.

<p align="center">
  <img src="docs/assets/figure-03.png" width="860" alt="Figure 3. (a) Weighted upstream distance against transport scale at smooth interfaces. (b) Weight distributions for the same state at three time steps. (c) Mean weights at smooth, compressive and expansive interfaces.">
</p>

*Figure 3 of the paper. Attention moves upstream as the transport scale grows (a, b) and concentrates on the nearest upstream cell at compressive jumps (c).*

## The idea

<p align="center">
  <img src="docs/assets/figure-01.png" width="760" alt="Figure 1. Query, key and value features from six candidate cells feed four attention heads. Their contexts and the query features pass to an MLP decoder that returns one face flux, used with opposite signs by the two adjacent cells.">
</p>

Cell averages advance with one shared flux per face,

<p align="center">u<sub>i</sub><sup>n+1</sup> = u<sub>i</sub><sup>n</sup> − λ (F̂<sub>i+1/2</sub> − F̂<sub>i−1/2</sub>),  λ = Δt/Δx,</p>

so the total is conserved by construction. Attention combines six candidate cells, i−2 to i+3. The query describes the interface: the cell averages on either side of the face and their fluxes, their mean and difference, λ and the signed local Courant number ν̄ = λ(u<sub>i</sub> + u<sub>i+1</sub>)/2. Keys describe each candidate: its state, flux and local Courant number, a smoothness indicator, its deviation from the interface mean, its position d<sub>j</sub> relative to the face and its alignment value a<sub>j</sub> = d<sub>j</sub> + ν̄, the offset from the departure point of the backward characteristic estimated from the interface mean state. Values carry each candidate's state, flux and local Courant number. Four heads of dimension eight feed an MLP decoder, which also receives the query. The network has 7,585 trained parameters; the same parameters serve every face and step, while the attention weights adapt to the local state.

Because the inputs are explicit, the study can both observe and change how surrounding states are aggregated:

| Probe | What changes | What is measured | Result at target 1.6 |
|---|---|---|---|
| Attention weights | nothing | weighted upstream distance; concentration by wave type | r = 0.97 with transport scale; 0.431 vs 0.242 |
| Transport input λ<sub>in</sub> = βλ | the Δt/Δx supplied to the flux (β = 0.75, 1.25), in every feature that depends on it; the update keeps λ | adjacent states, front speed, additional displacement | same sign in 13/22 (50/70 over all targets) |
| Uniform weights | every head's weights set to 1/6, projected values kept | excess upward variation near the shock | higher in 12/12; 0.026 → 0.277 (median over the interactions of each one's median over 1.25 ≤ t/t<sub>a</sub> ≤ 2) |
| Zero context; frozen initial weights | weighted context removed, query-to-decoder path kept; or the initial weights reused on the same faces, heads and candidates while values and queries update | median local-field error over t/t<sub>a</sub> = 1.25–2 | larger in 12/12 full trajectories, each median over the frames that remain finite (Case 5's zero-context trajectory fails at its last update); in identical-state restarts, frozen weights larger in 30/36 after four updates |
| Local perturbations | one cell ±ε | central and one-sided flux responses | 0/72 within 25% (0/216 over all three targets) |

<p align="center">
  <img src="docs/assets/figure-05.png" width="720" alt="Figure 5. (a–c) Adjacent-state mean, front speed and additional displacement when only the supplied transport input is scaled by 0.75 or 1.25. (d, e) Velocity profiles with uniform weights at t/ta = 1.5 and 2. (f) Excess upward variation normalized by the initial jump.">
</p>

*Figure 5 of the paper, Case 9 at target Courant number 1.6. Scaling only the supplied transport input (λ<sub>in</sub> = 0.75λ or 1.25λ) changes the adjacent states and the front speed (a, b). At t/t<sub>a</sub> = 2 the tracked additional displacement is +0.191 and −0.167 cells and the state integral +0.234 and −0.223 cells (c). Uniform weights add oscillations to the left of the shock (d, e) and raise the excess upward variation (f).*

## Quick start

From the repository root:

```bash
python -I -B study/verify.py --hashes-only  # file hashes only: Python 3.10+ alone
python -m pip install numpy                 # the eight data checks also need NumPy
python -I -B study/verify.py                # file hashes and the eight data checks
python -m pip install -e ".[dev]"           # model package: PyTorch 2.14 or later, below 3
python -I -B study/history/replay.py        # rerun the frozen model on Case 9 and compare with the stored states
```

`study/verify.py` reads stored data only. It checks the SHA-256 of every file listed in `MANIFEST.sha256` and, in a few seconds, recomputes the reported values of Tables II–XXV and the inputs of the data figures from the stored fields, fits and timing records, with no GPU, network or model installation. Fronts are not refitted and timings are not re-measured.

### Installation

```bash
git clone https://github.com/Jinyoung-Jeong/attention-shock-capturing.git
cd attention-shock-capturing
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/smoke_test.py           # CPU check with the frozen model and a trained 1D model
```

The package needs Python 3.10+ and PyTorch 2.14 or later (below 3). Use a matching CUDA build for GPU runs; on a CPU-only machine, install PyTorch from its CPU index first (`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`). The [recorded environment](environment/EXPERIMENT_ENVIRONMENT.md) lists the versions used for the reported runs.

## Where the paper is in the code

| Paper | Code and data |
|---|---|
| Burgers problem, interaction family and exact reference (Sec. 2, Eqs. 1–3, Table I, Appendix A.1) | `reference` in [`study/history/check_history.py`](study/history/check_history.py): exact cell averages from differences of the periodic Lax–Hopf potential at cell edges, stored with each [history](study/history/README.md). (The package's `InviscidBurgers1D.lax_hopf_cell_average` averages the pointwise solution at eight midpoints per cell, the training-target construction of Appendix B.2; it is not the interaction reference.) |
| Conservative update and transport scale (Sec. 3.1, Eqs. 4–10) | `conservative_update_1d` in [`numerics.py`](src/transport_attention_fv/numerics.py); features in [`models.py`](src/transport_attention_fv/models.py) |
| Features, attention and decoder (Sec. 3.2, Eqs. 11–19, Fig. 1, Appendix B.1) | `BurgersFaceAttention1D` and `MultiHeadFaceAttention` in [`models.py`](src/transport_attention_fv/models.py); frozen checkpoint [`burgers_1d_frozen_paper.pt`](checkpoints/samples/burgers_1d_frozen_paper.pt) |
| Training distribution, loss and schedule (Sec. 3.3, Appendix B.2, Eqs. B1–B5, Fig. 7) | Point-sampled top hats of Eq. (B1): `draw` in [`check_benchmarks.py`](study/benchmarks/check_benchmarks.py), which [`check_inputs.py`](study/history/check_inputs.py) uses for Fig. 7 and the 512 diagnostic fields; `gradient_weighted_mse`, `rollout_loss` in [`training.py`](src/transport_attention_fv/training.py). The package's `periodic_top_hats_1d` in [`initial_conditions.py`](src/transport_attention_fv/initial_conditions.py) integrates the top hats over each cell and generates the released 1D datasets used by the controls trained from initialization. |
| Numerical diagnostics (Sec. 3.4, Tables II–III; Appendix F, Tables XII–XIII and XVI, Figs. 9–10) | [`study/benchmarks/`](study/benchmarks/README.md) |
| Front and adjacent-state measurement (Sec. 4.1, Appendix C) | [`study/metrology/`](study/metrology/README.md), [`study/motion/`](study/motion/README.md) |
| State changes and front motion (Sec. 5.1, Fig. 2, Appendix D.1, Table IV) | [`study/transport/`](study/transport/README.md), [`study/history/`](study/history/README.md) |
| Aggregation across transport scales and wave structures (Sec. 5.2, Fig. 3, Table V, Fig. 8) | [`study/transport/`](study/transport/README.md) |
| Modified aggregation and motion (Sec. 5.3, Fig. 5, Tables VI–VII, Appendices D.3–D.5) | [`study/transport/`](study/transport/README.md), [`figure5.py`](study/motion/figure5.py) |
| Attention and flux responses (Fig. 4, Appendices D.6 and G.3, Tables XVIII–XIX, Figs. 11–12) | [`study/response/`](study/response/README.md) |
| Classical comparisons and cost (Appendix E, Tables VIII–XI; Appendix F.3, Tables XIV–XV) | [`study/benchmarks/`](study/benchmarks/README.md) |
| Extraction sensitivity, constant-state law, trained controls, repeats, resolution and WENO diagnosis (Appendix G, Tables XVII, XX–XXV) | [`study/motion/`](study/motion/README.md), [`study/response/`](study/response/README.md) |

The [study guide](study/README.md) lists every figure and table with its files.

## Reproduce the paper

**1. Check the stored data against the paper.** `python -I -B study/verify.py` verifies the SHA-256 of all files listed in `MANIFEST.sha256` and runs eight checks. They reapply the published acceptance gates to the 1,296 synthetic and 4,956 reference calibration windows, keeping all 66 rejected rows; recompute the motion, transport, response and numerical-diagnostic statistics from the stored fields, fits and timing records; and compare Tables XVII–XXV at the printed precision. One last-decimal difference is reported: Table XX prints 0.015690 for the full-attention adjacent-state error, and the median recomputed from the stored frames, 0.0156894914…, rounds to 0.015689. Add `--verbose` to print each check's detailed output.

**2. Rerun the frozen model.** After installing the package, `python -I -B study/history/replay.py --all` recomputes all 36 histories (12 interactions × 3 target Courant numbers, six arms each) on the CPU in float64 and compares them with the stored states and attention weights. It takes about 15 s; in our run the largest state difference, scaled by max(1, |u|), was 3 × 10⁻¹⁰, and the one stored failure (a zero-context control) failed at the same step. [Refitting the fronts](study/metrology/README.md) from the cell averages is a separate, optional step.

**3. Train new models.** Training reads its datasets from `artifacts/production/data/`. Either extract `burgers_1d_data.zip` from the [v0.1.0 release](https://github.com/Jinyoung-Jeong/attention-shock-capturing/releases/tag/v0.1.0) as described in [release assets](docs/RELEASE_ASSETS.md), or generate the data, and then train:

```sh
python scripts/generate_data.py --config configs/production/burgers_1d.yaml --device cuda:0
python scripts/train.py --config configs/production/burgers_1d.yaml --seed 2027 --device cuda:0
```

These commands follow the nominal protocol of Appendix B.2; the controls of Appendix B.3 use seeds 2027–2029. Both scripts use `--device cuda:0` unless told otherwise. The original model's random seed and training draws were not recorded, so retraining gives a new model, not the frozen one. Both scripts check existing data against their manifest, and training stops without one unless `--allow-unverified-data` is given. For runs started with v0.3.2 or later, an interrupted run resumes from its latest checkpoint only with the same data and its own best checkpoints, and training does not start in a folder that holds best checkpoints without a latest one, such as released checkpoints. The [reproduction guide](docs/REPRODUCIBILITY.md#4-trained-models-appendices-b3-and-g) gives the commands for the uniform-aggregation and ordered-stencil MLP controls and links the released checkpoints.

## Data

[`study/`](study/README.md) holds the stored inputs and outputs behind the paper's tables and data figures: the 36 stored histories (initial field, time grid, exact reference, six arms and the attention weights at three faces near the front), front-fit calibration windows and fits, fitted fronts and speeds, transport-input and uniform-weight interventions, local perturbation responses and the fields of the numerical diagnostics. Failed trajectories and rejected measurements are kept.

## Scope

The flux is a surrogate trained at one resolution and studied at fixed grids and time steps. Mass is conserved to rounding error, but convergence under refinement is not established, the update is not total-variation diminishing, and one of 256 random fields fails at target 1.6. Attention weights describe how candidate cells are combined; flux responses are measured separately.

## Repository map

```text
study/                       interaction data and the checks behind the tables and data figures
  history/                   36 stored histories, exact references, model replay
  metrology/                 front-fit calibration: 1,296 synthetic and 4,956 reference windows
  motion/                    fitted fronts, adjacent states, speeds, additional displacement
  transport/                 weights, wave classes, transport-input and uniform-weight runs
  response/                  local perturbation responses, attention–response pairs, controls
  benchmarks/                standard waves, amplification, energy, classical comparisons, cost
  verify.py                  file hashes and the eight data checks
src/transport_attention_fv/  model, equations, finite-volume update and training
checkpoints/samples/         frozen model of this study and one full-attention control
configs/, scripts/           data generation, training, smoke test; asset, environment and source-hash helpers
data/samples/                a small 1D trajectory for the smoke test
docs/                        research page and overview, reproduction and release-asset guides, terminology
environment/                 recorded experiment environment and the public dependency set
tests/                       unit and release tests
```

## Citation and license

Please cite this repository with the metadata in [`CITATION.cff`](CITATION.cff). Citation details for the paper will be added when it is published.

Authors: Jinyoung Jeong, Joseph B. Choi, Xinlun Cheng, H. S. Udaykumar, Sanghun Choi and Stephen S. Baek.

The code is released under the [MIT License](LICENSE). The data, result tables and model checkpoints, including those attached to the releases, are released under [CC BY 4.0](LICENSE-DATA.md). Figures from the paper in `docs/assets/` belong to the authors and are covered by neither license.
