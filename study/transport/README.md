# State transport during rarefaction–shock interaction

These records support the physical study of how the states reaching a shock change its velocity and subsequent displacement. Run the checks from the repository root with Python 3.10 or newer and NumPy.

```sh
python -I -B study/transport/check_transport.py
```

The default command only reads data. To obtain the numerical curves, pass a **new** directory name after `--export`.

```sh
python -I -B study/transport/check_transport.py --export transport-curves
```

The script uses [archived cell averages](../history/) and [selected front measurements](../motion/selected/) alongside the files here. It requires neither a trained model nor a GPU. The calculations start from saved solutions, measurements, weights and restart errors. Reproducing the underlying neural trajectories, the front fits and the original typeset graphics are separate tasks.

## Reading the physical experiment

Table I crosses three signed initial shock velocities `m`, two state jumps `A` and two separations `g`. Form the Cartesian product of `(-0.25, 0, 0.25)`, `(1, 2)` and `(1/32, 1/16)` with the last coordinate varying fastest. Cases are zero-based. Each of the 12 conditions uses three target Courant numbers. The 36 runs therefore repeat the same 12 physical conditions. The target Courant number labels the schedule. The actual ratio `lam` is the time increment divided by the cell width and may differ from that label.

The front starts at 0.5 and the fan at `0.5 − g`. Reference arrival occurs at `2g/A`. Normalized time `tau` divides physical time by that arrival time. Case 9 uses `m = 0.25`, `A = 1` and `g = 1/16`. Its arrival time is 0.125. At target 1.6 the step ratio is 2 and the initial grid Courant number is 1.5.

| Paper item | Input and calculation | Optional export |
|---|---|---|
| Table I | The 36 `case*_cfl*.npz` archives. Check the initial state, final time and every time increment. | `table_I_conditions.csv` |
| Fig. 2 | Case 9 at target 1.6. Selected position and fitted one-sided states in `all_motion.csv`, five-position slope and corresponding reference slope in `all_speed.csv`. Departures from the initial straight path are in cells. Missing speeds at the ends are blank. | `fig2_curve.csv` |
| Fig. 3(a) | Compute the weighted upstream distance from all six weights and the sign of the mean velocity. Correlation and origin-constrained slope use all 56,220 smooth interfaces. The display sample draws 2,600 interfaces without replacement with NumPy `default_rng(0)`. | `fig3a_scatter.csv` |
| Figs. 3(b) and 8 | Average four heads at the same reference interface and projected state for each schedule. Fig. 3(b) uses the `tau = 1.5` subset of Fig. 8. | `fig8_matched_heads.csv` |
| Fig. 3(c), Table V | Group wave weights by archived class and initial field. The displayed offset is positive upstream. | `fig3c_class_profiles.csv` |
| Fig. 5(f), Appendix D.4 | Check all 9,912 frame–arm records and recalculate the excess upward variation for the 9,911 finite profiles. Use consecutive cell centres within 0.04 of the reference front. Subtract the reference positive variation, clip at zero, then divide by A. The export contains the learned and uniform curves of Case 9 at target 1.6. | `fig5f_variation.csv` |
| Fig. 6 | Case 9 at target 1.6. Full fields for all 33 times and 256 cell centres, including the initial state. | `fig6_profiles.csv` |
| Table IV | Baseline accepted position counts, absolute final position errors in cells and the median absolute corrected state–speed residual over accepted, non-crossing velocity windows at `tau ≥ 1.25`. | Terminal |
| Table VI | Counts of intervals and paired velocity windows, distinct case counts and median absolute endpoint differences from `trajectory_segments_new.csv` and `paired_speed_new.csv`. Multiple intervals may belong to one case. | Terminal |
| Table VII | Within each starting state, compare the altered and learned local RMS errors at one and four updates. Count increases, decreases and ties separately. The reported median uses the 36 paired differences at four updates. | Terminal |
| Appendix D.5 | Compare the additional input multipliers at a fixed physical step. Reintegrate the fitted adjacent-state difference with the trapezoidal rule. | Terminal |

## Data conventions

- **Wave classes.** `wave_classes.npz` has 512 fields × 256 interfaces, ordered by field and face. `sample` identifies the field. `labels` stores 1 for smooth, 2 for compressive, 3 for expansive and 0 for unclassified. The cutoffs use 2% and 35% of each field's largest absolute jump, with nonzero mean velocity required for the smooth class. The arrays contain preassigned labels. Rebuilding those labels from a fresh sample is outside this check.
- **Candidate order.** `weights` holds head-averaged weights in physical left-to-right order. For negative mean velocity, `aligned_weights` reverses that order. The archived `offsets` then place upstream at negative offsets. Use their negatives for publication coordinates. The nearest upstream candidate is column 2 (zero-based) of the aligned array. The profile first averages faces within each field, then weights those field means equally. Entropy and asymmetry average over individual faces. `wave_classes.json` preserves the original metadata. Use `slope_through_origin` for Fig. 3(a). The field `slope` is the fit with a free intercept.
- **Fixed-state comparison.** `heads.csv` contains 864 records. The two sources are the projected reference and the free trajectory. Figures 3(b) and 8 use only `reference_state`. At `tau = 1.5` the upstream-positive reaches are 0.257, 0.337 and 0.451 cells. The coefficients describe information aggregation. Signed flux responses to individual perturbations require the separate perturbation experiment.
- **Matched restarts.** `restarts.csv` contains 108 starting states × six arms (the unmodified flux and five interventions) × two observation times: 1,296 rows for 648 short restarts. Each restart uses projected reference cell averages. The local window stays fixed within 0.06 of the initial reference shock. `fixed_initial_weights` keeps its restart weights at the same faces and candidate positions across four updates. This explains the 36 first-step ties at target 1.6.
- **Profile variation.** `local_oscillations.csv` includes all six arms. The excess-variation statistic uses finite profiles even when the front fit is rejected. At target 1.6 the median across 12 within-case medians after `tau ≥ 1.25` is 0.026 for the learned flux and 0.277 for uniform weights. The stored `reference_upward_variation` has already been divided by A.
- **Wider transport-input range.** `input_scale_rollouts.npz` stores three runs in multiplier order 1, 0.5, 1.5. The states array contains two extra time points beyond `tau = 2` for centred velocity windows. The stopping rule is a nonfinite state or a maximum absolute state exceeding 10⁶. The multiplier 0.5 stops at `tau = 0.9375`, leaving the last retained state at 0.875. The array `stopping_states` retains the triggering state. The input multiplier 1.5 has 13 jointly accepted times in [1.25, 2]. `input_scale_motion.csv` and `input_scale_audit.json` provide the fits and recorded checks. The tracked increment is −0.223 cells and the state integral is −0.497 cells. The 0.273-cell endpoint gap and 0.403-cell maximum gap limit the interpretation of this comparison.
