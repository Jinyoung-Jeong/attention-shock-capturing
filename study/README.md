# Linking State Transport to Shock Motion Using a Conservative Learned Flux

How do the states carried by a rarefaction reach a shock and change its trajectory? The study follows 12 physical configurations at three target Courant numbers. The first result to check is the distinction between **baseline motion** and **the additional displacement caused by changing the transport input**.

![Reference and learned state histories, fitted front speed and displacement for Case 9](../docs/assets/figure-02.svg)

For Case 9 at target 1.6, tracked baseline motion is 3.56904 cells. Integration of the fitted adjacent states yields 3.52676 cells. Across the 12 cases and three target Courant numbers, comparing the signs of the smaller changes caused by an intervention gives 50/70 agreements for the selected-profile extraction and 46/70 for the two-affine extraction. These comparisons use common accepted intervals. None of the 216 local perturbation probes meets the joint 25% test. Attention weights describe candidate selection. They cannot substitute for a signed response measurement.

## First run

Use a complete checkout or extract the whole archive. From its root, run the first command with Python 3.10+ to check the files. The second requires NumPy and runs all eight data checks. Both are read-only. Add `--verbose` to see the details. No GPU, network, model installation or external research directory is required for this route.

```sh
python -I -B study/verify.py --hashes-only
python -I -B study/verify.py
```

The manifest verifies the listed bytes. Use a checksum from a trusted channel to establish which release you have. To reproduce individual analyses, follow the links below. Some scripts offer optional exports to a new path.

## Which files support each result?

| Manuscript location | Start here | What is available |
|---|---|---|
| Fig. 1, Table I, model and update | [Shared model](../src/transport_attention_fv/models.py), [history guide](history/README.md), [physical conditions](transport/README.md) | Candidate features, four heads, shared face update, 12 initial states, 36 schedules and six arms. Fig. 1 is an architecture schematic. |
| Tables II–III | [Numerical diagnostics](benchmarks/README.md) | Constant-state residual, shock speed, rarefaction, mass, amplification and variation |
| Figs. 2–3, 6, 8 and Tables IV–V, VII | [Transport](transport/README.md), [saved states](history/README.md) | Front motion, one-sided states, 512-field weight diagnostics, distance and wave classes, 648 short restarts (108 starting states × six arms, compared after one and four updates) and plot-ready exports |
| Fig. 4, Figs. 11–12 and Appendix D.6 | [Matched responses](response/README.md) | Inputs, attention and response profiles, perturbation gates and face IDs. [Fig. 4](../docs/assets/figure-04.svg) is an author-supplied reference graphic. |
| Fig. 5 and Table VI | [Motion](motion/README.md), [transport-input runs](transport/README.md) | Selected fronts, paired cases, additional displacement and variation. [Panel data and optional plot](motion/figure5.py) |
| Fig. 7 and Appendix B | [Validation profiles](history/check_inputs.py), [ensemble](benchmarks/README.md) | Generation rule and the first three of the 512 fields generated from seed 42 onward. The historical online training sample list is unavailable. |
| Appendix C.1–C.3 | [Calibration and search](metrology/README.md), [front fits](motion/README.md) | Search ranges, fit routines, 1,296 synthetic tests, 4,956 reference windows and all 66 rejected rows. Includes retained and excluded measurement records. |
| Appendix E, Tables VIII–XI | [Reliability and cost](benchmarks/README.md) | Initial and reference fields, method outputs, step/grid sweeps and historical GPU repeats |
| Appendix F, Tables XII–XVI and Figs. 9–10 | [Refinement, variation and cost](benchmarks/README.md) | Saved fields, linearized updates, amplification curves, variation time series, classical comparisons and graded grids |
| Appendix G, Table XVII | [Common intervals](motion/README.md) | Both front extractions, eligibility, 24 displayed numbers and sign comparisons |
| Tables XVIII–XXV | [Perturbations, controls and motion](response/README.md) | Table strings, input records, independent aggregations of saved quantities and rounding notes |

## Three paths through the data

1. **Inspect measurements.** [check_windows.py](metrology/check_windows.py) reapplies the published gates to archived errors. The selected method accepts 1,278/1,296 synthetic tests and 4,908/4,956 reference windows. The maxima 0.051 cell and 0.083A cover **all** synthetic tests, including the 18 rejected windows.
2. **Recompute observables.** [check_motion.py](motion/check_motion.py) uses fitted states and joint eligibility. [check_response.py](response/check_response.py) checks response signs and magnitudes. The selected and two-affine measurements are related views of the same trajectories. They are not separate ensembles.
3. **Start earlier in the calculation.** [Rebuild reference solutions and optionally replay the frozen model](history/README.md) or [refit selected fronts](metrology/README.md). These optional runs are separate from the stored-data checks. The two-affine route starts from archived fits. No original training seed is inferred.

### Interpretation and precision

- Archive indices start at zero. The 216 six-arm trajectories include one failed zero-context control. The 216 local perturbation probes are a different population. Do not remove failures from the denominators.
- The supplied time ratio λ = Δt/Δx and the target Courant number have different meanings. In a transport-input intervention only the former changes **inside the model**. The actual update remains on the assigned time grid.
- In Table XX the recorded Full adjacent-state error is 0.015690. Recomputed as the median over the 35 case–seed conditions of each condition's median over its jointly accepted frames, it is 0.0156894914490718, which rounds directly to 0.015689. The archive retains both the display and its supporting values. The 34/35 and 33/35 comparisons are unchanged.
- Tables XX–XXI are computed from the archived records of the control rollouts. Rolling the ordered-stencil MLP controls out again amplifies rounding differences between CPU math libraries, so their individual final errors can differ from the archived values by up to 22%; Full stays lower than both trained controls in every condition. The [response guide](response/README.md#rolling-the-controls-out-again) gives the measurements and a script that repeats them.
- The package supports numerical checks and figure inputs. It does not regenerate every typeset figure, refit the two-affine extraction, re-measure the recorded device timings (the timing records are included) or reproduce the original training process.

## Verification scope

The data checks have been run with Python 3.12 (NumPy 1.26) and Python 3.13 (NumPy 2.5); all 36 reference histories agreed with the stored cell averages. CPU replays with PyTorch 2.14 and 2.16 used the supplied model source and checkpoint, and the valid/failed masks matched at every step. With PyTorch 2.14 the largest error on a live state, scaled by max(1, |stored value|), was below 5×10⁻¹⁰ and the largest absolute difference in the saved attention weights below 3×10⁻⁹; with PyTorch 2.16 they were 3.2×10⁻¹⁰ and 1.7×10⁻⁸. The replay's regression tolerance is 10⁻⁷. Small floating-point differences can accumulate differently in other environments.

The measurement checks distinguish using stored fit values from refitting cell averages. The full selected-front refit (`check_windows.py --refit-motion`, about three minutes on a CPU) has been run to completion in fresh environments: every acceptance decision agrees (4,793 fronts and 3,972 speeds). The largest differences between accepted and stored estimates were 1.2–1.6×10⁻⁴ cell in position, 5.3–5.5×10⁻⁵A in state and 1.2–5.2×10⁻⁵A in speed. They vary with the CPU and the linear-algebra library, because nearly tied candidates of the grid search can be ranked differently ([calibration guide](metrology/README.md)). Rolling the nine trained controls out again (`response/replay_controls.py`) reproduced the archived Full and trained-Uniform errors to within 6×10⁻⁵ relative error; the spread of the MLP errors is given in the [response guide](response/README.md#rolling-the-controls-out-again). A clean installation in a fresh environment has passed the data checks, the tests and the replay; reproduction by an outside user remains a separate check.
