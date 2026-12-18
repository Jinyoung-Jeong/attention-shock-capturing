# Paired flux response and controlled diagnostics

From the repository root, run the following command with Python 3.10 or newer and NumPy. All inputs live in this directory. The checker reads these files without writing to disk.

```sh
python -I -B study/response/check_response.py
```

The script recomputes the D.6 response errors and aggregates Appendix G from saved flux secants, fields of attention statistics, fitted front histories and control measurements. It needs neither a GPU nor a checkpoint. Its scope excludes generating new trajectories, refitting the original cell averages and rerendering the figures.

## How to interpret the checks

The nine tables have 44 rows and 259 displayed cells, including labels and paired entries. [tables.json](tables.json) keeps the English headings and cell strings of the article's tables. “Selected profile” and “Two affine” name the two front extractions, as in the paper. The code checks that regenerated rows agree at the displayed precision with the following documented exception.

**Table XX, first row, Full.** The saved display is **0.015690**. The median over the 35 case–seed conditions, each first reduced to its median over the jointly accepted frames, is **0.0156894914490718**, which rounds directly to **0.015689** at six decimal places. The checker prints this last-place difference and separately checks the underlying value. It leaves the archived display unchanged. The count of cases where Full has lower adjacent-state error remains 34/35 against Uniform and 33/35 against the ordered MLP. The source of the rounding difference has not been established.

**Table XXI and new rollouts.** The checker computes Tables XX and XXI from the archived records of the control rollouts; it does not roll the models out again. In the CPU replays reported in [the next section](#rolling-the-controls-out-again), the Full and trained-Uniform medians matched Table XXI at the displayed precision; individual ordered-stencil MLP errors varied with the CPU and math library.

| Location | Files | Aggregation |
|---|---|---|
| D.6 and Table XVIII | [Original signed influence maps](probes/influence_maps.csv), [original scores](probes/response_metrics.csv), [matched secants](profiles/signed_profiles.csv) | Match by case, target Courant number, time index, face and perturbation fraction. Recompute both errors over 33 signed offsets. At each target, 72 conditions enter the median. |
| Table XVII | [Intervals](fronts/intervals.csv) | Use the longest jointly accepted interval for each case and intervention. Count equal endpoint signs and take separate medians of the absolute gap and relative gap. |
| G.2 | [Baseline curves](time/absolute_curves.csv), [intervention curves](time/beta_curves.csv), [one-step pairs](time/paired_one_step_AB.csv), [rollout pairs](time/paired_rollout.csv) | Check Case 9 travel and the measured-law endpoint gaps of 0.0331 and 0.0621 cells. At target 1.6, setting A has the smaller nonuniform flux error in 41/48 continuation tests and the smaller final field error in 22/24 comparisons with B. |
| Table XIX | [Conditions](profiles/conditions.csv), [attention](profiles/attention.csv), [profiles](profiles/signed_profiles.csv) | Measure the weight centroid against the signed transport scale on all 16 sine faces per target. Error medians use 20 perturbations whose six-cell range exceeds 2% of the global maximum absolute state. |
| Tables XX–XXI | [Post-interaction frames](controls/physics_front_frames.csv), [rollouts](controls/physics_rollout_metrics.csv), [model selection](controls/selection.csv) | Restrict front comparisons to common two-affine acceptance across three architectures at target 1.6. Take a median within each case–seed condition, then across the 35 eligible conditions. The 247 accepted frames out of 306 differ from the final-time coverage. Final field errors use all trajectories, with no extraction mask. |
| Table XXII | [Regional averages](repeats/regional_per_field.csv), three smooth-face arrays in `repeats/` | Each file stores the flattened face identifiers (`face_id`), the mean-state transport scale (`target`) and the weighted upstream distance (`reach`) of 56,220 smooth interfaces. Correlation and through-origin slope use individual faces. The nearest-upstream weights average over 512 fields within each region. These repeated realizations (Appendix B.3) are distinct from the controls of Tables XX–XXI. |
| Tables XXIII–XXIV | [Trajectories](fronts/trajectories.csv), [schedules](fronts/schedules.csv) | Compute baseline RMS errors and intervention-minus-baseline shifts on matching physical times for Case 9. Integrate half the sum of the two fitted states by the trapezoidal rule. Position and travel use physical distance. |
| Table XXV | [Learned and WENO histories](fronts/weno.csv) | Use common accepted post-interaction frames with the selected extraction. Travel and endpoint errors are in cells on the 256-cell grid. |

## Rolling the controls out again

[replay_controls.py](replay_controls.py) rolls the nine released controls out again for the 324 archived trajectories (108 case–target–seed conditions × three architectures). It reads `reported_checkpoints.zip` of release v0.1.0 ([release assets](../../docs/RELEASE_ASSETS.md)) without extracting it, needs the installed package and takes about 10 s on one CPU thread:

```sh
python -I -B study/response/replay_controls.py --archive ../release_assets/reported_checkpoints.zip
```

On one Intel Xeon CPU with AVX-512 (Python 3.13, PyTorch 2.16.0+cpu, float64, one thread), the replays reproduce the archived Full and trained-Uniform final-field errors to within 6 × 10⁻⁵ relative error. The ordered-stencil MLP rollouts amplify rounding differences. Under three Intel MKL code paths (the default on this AVX-512 CPU, `MKL_CBWR=AVX2` and `MKL_CBWR=COMPATIBLE`), individual MLP errors differed from the archived values by more than 1% in at least one of the three settings in 34, 22 and 4 of the 36 conditions at targets 0.4, 0.8 and 1.6, and by up to 22%. Raising one cell by one ulp after the first update (Case 1, target 1.6, seed 2028) changed that trajectory's final error from 0.035146 to 0.032198, from 0.030406 to 0.035710 and from 0.039978 to 0.035173 in the three settings (8–17%). The seed-2029 median at target 1.6 was 0.015582–0.015662 against the archived 0.015603; the other Table XXI entries were unchanged at the displayed precision. In every setting Full had a lower final error than both trained controls in all 108 conditions. [replays.csv](controls/replays.csv) lists the archived error and the three replays of every trajectory (`mkl_avx512`, `mkl_avx2` and `mkl_compatible`), and `check_response.py` checks that it covers each trajectory once and gives the figures above. The script prints the CPU capability and `MKL_CBWR` of a new run: compare it with the column of the same code path. With `--output FILE` it writes the archived and replayed error of every trajectory to a new file; it refuses an existing file.

## Figures 4, 11 and 12

Join the [four figure conditions](profiles/figure_conditions.csv) to [input states](profiles/state_profiles.csv), [weights](profiles/attention.csv) and [signed profiles](profiles/signed_profiles.csv) by `condition_id`. Each has 33 state rows, 24 head-by-candidate weights, and 99 response rows across the three operators.

| Figure | IDs | Input |
|---|---|---|
| 4 | 445 | Case 9 after arrival, normalized time 1.5 |
| 11 | 1300, 1460 | Sine face 128, target 0.4 and 1.6 |
| 12 | 435, 445 | Case 9 before and after arrival, normalized times 0.5 and 1.5 |

The target face sits at zero on the horizontal axis. Subtract 0.5 from each integer offset to locate its cell center. Four heads use offsets −2 through 3. Each response is a target-minus-anchor time-averaged flux contrast evaluated on the same represented piecewise-constant state. The plus secant uses the perturbed value minus the baseline. The minus secant uses the baseline minus the negatively perturbed value. Their half-sum and half-difference give the central and even responses. Compare `full` and `freeze_smoothness` with `reference`. The latter learned replay holds the smoothness feature at its unperturbed value. The original model meets the central relative error threshold of 25% in 4, 6 and 0 conditions by increasing Courant target. No condition meets the one-sided threshold, so none meets both.

The additional [path allocations](profiles/path_allocations.csv), [logit statistics](profiles/centered_logits.csv), [constant-state law](time/constant_law.csv) and [dynamic controls](time/representative_factorial.csv) support inspection of the reported diagnostics. The script checks their file digests. It does not regenerate every intermediate diagnostic. For the separate time-input controls, A uses the baseline step and input, B varies the input alone and C varies both. The local step ratio and target Courant number are distinct.

[sources.json](sources.json) records source labels, SHA-256 digests, transformations and output digests. Keep the CSV bytes and line endings unchanged. The source archive and research directory are unnecessary for these checks.
