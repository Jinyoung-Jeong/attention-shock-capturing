# Numerical diagnostics, classical comparisons and cost

Run from the repository root with Python 3.10 or newer and NumPy installed.

```sh
python -I -B study/benchmarks/check_benchmarks.py
```

The script reconstructs the random initial fields, recomputes error statistics from stored solutions where available, reconstructs Fourier amplification from saved update derivatives, and aggregates recorded timings. It checks counts and consistency against the saved data. It does not train or run a neural model, generate the reference trajectories anew, or time the current machine. Load all NPZ files with `allow_pickle=False`.

## Data map

| Manuscript item | Records and interpretation |
|---|---|
| Tables II–III | `constant_state_consistency.csv` uses the legacy column `cfl` for the supplied step ratio λ = Δt/Δx. The corrected residual subtracts the common output at zero before comparison with the physical flux. The actual local Courant number is λ times the absolute state. Use the rows at time 0.125 of `riemann_shock_speed.csv` for the speed comparison. `sonic_rarefaction.csv` spans C = 0.4 to 1.6. For these last two tables, divide the absolute sum difference in `mass_error` by the cell count (256 for the rarefaction) for the unit-domain mass error. Other Table II entries draw on the refinement, amplification and energy diagnostics below. |
| Tables VIII and XIV | `ensemble_L1_original_fields.npz` contains the original initial and reference cell averages, final times, accepted integer seeds, method names, targets, and final fields in target × method × sample × cell order. Compare `ensemble_precision.csv` (VIII) and `ensemble_L1_per_sample.csv` (XIV) by target, method and zero-based sample. Both tables use float64. |
| Tables IX and X | `sine_final.npz` keys are indexed by `sine_sensitivity.csv`. The pre-shock sine has mean 1, amplitude 0.5, one period and final time 0.15. The script computes exact cell means via characteristic inversion. Table IX uses five distinct configurations because 256 cells and 72 updates appear in both comparisons. Table X uses 4,608 updates. |
| Table XI | `gpu_repeats.csv` retains the 60 measured runs for the reported models, batch size eight and two schedules. Median and 10th–90th percentiles are over 15 repetitions per setting after three warm-ups. Times are per batch, while updates and flux evaluations are per trajectory. The validation batch is separate from Table VIII. The recorded configuration was an RTX A6000, PyTorch 2.5.1, CUDA 12.1, float32 with TF32 disabled. |
| Table XII | `refinement_fields.npz` contains initial, final and reference cell averages for each row of `fixed_cfl_refinement.csv`. The shock error integrates the absolute difference over cell centers within (0.25, 0.75), retaining the full-grid cell width. Use the full-domain error for the smooth wave. |
| Figure 9 | `amplification_curves.csv` contains 129 angles for each of 292 uniform-state settings, indexed by `setting_id`. Panels a and b use a subset. Panel c uses `constant_effective_speed.csv`. Panel d uses `amplification_summary.csv` with maxima over 1,025 angles. The checker reconstructs the complex response by applying the saved Jacobian rows in `linearized_update.npz` to Fourier modes at signed cell offsets. |
| Table XIII and Figure 10 | `interaction_entropy_timeseries.csv` and `interaction_entropy_summary.csv` cover 12 baseline interactions at three target Courant numbers. Use case 9 for panels a–c. Energy and total variation are divided by their own initial values. Extrema are differences from initial extrema. `ensemble_entropy_summary.csv` gives the separate 256-field counts. The energy threshold is 10⁻¹² times max(1, initial energy). Panel d uses all 18 recorded states of `failed_trajectory.csv`, sample 141, accepted seed 185, C = 1.6. Normalize energy, TV and realized C by their initial values. |
| Table XV | `accuracy_cost.csv` gives 12 interactions × three target schedules × three methods. The error is the median of each trajectory's final L¹ divided by its jump A. `timing_repeats.csv` gives five timed rollouts per combination following warm-up. Take the median within each condition before the median across conditions. CPU timings used float64, batch size one and one thread. |
| Table XVI | `geometry_all_refinements.csv` lists cases 1, 5 and 9 for means −0.25, 0 and 0.25. At each resolution the `graded_grids.npz` keys store edges, final state and final reference. Weight each absolute difference by its cell width. The table uses N = 256. |

## Interpretation and provenance

The random-field generator uses CPU MT19937 words beginning with seed 42. Samples below initial peak speed 0.3 are skipped. The first 256 accepted top-hat fields are part of the 512-field diagnostic collection. These fields were used during method development. They form a fixed test set and do not establish a sealed holdout or full disjointness from the original online training stream. The audit reconstructs every supplied initial array exactly and verifies the sample-dependent terminal time. For each field, the three step schedules use 80, 40 and 20 updates, respectively.

In Tables VIII and XIV, the error summaries use all finite completions, including trajectories above the L² threshold. The separate passing set also requires final L² below one. Aborted trajectories have missing errors and remain in the denominator for completion. Table VIII reports the original median mass drift among passing runs, retaining the original arithmetic reduction order. The per-sample L¹ reanalysis can give different mass roundoff.

The 40 interaction-range settings and 280 generator-envelope settings use different filters. The former allow a zero background. The latter require absolute background at least 0.3 and λ at most 1.6/0.3. The full sweep also retains the two λ = 6.4 stress cases. Their maxima exceed the envelope maximum. Amplification above one is counted with a 10⁻¹⁰ margin.
