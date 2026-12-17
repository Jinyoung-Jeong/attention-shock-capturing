# Front motion and the common-interval comparison

Run from the repository root with Python 3.10 or newer.

```sh
python -I -B study/motion/check_motion.py
python -I -B study/motion/figure5.py
python -I -B study/motion/figure5.py --output figure5.png
```

The first command uses only the Python standard library. It prints JSON with recalculated counts, differences from stored values, Table XVII and case 9. A discrepancy outside the checks raises an error. The second checks the inputs for all six panels with NumPy. The optional third command also needs Matplotlib and writes a new PNG. It will refuse to replace an existing file. The new rendering uses the same quantities as the paper and its own styling.

## What is measured

A case number from 0 through 11 indexes the ordered product of mean (−0.25, 0, 0.25), initial jump A (1, 2) and gap (1/32, 1/16), with gap varying fastest. Each field uses three nominal Courant numbers (0.4, 0.8, 1.6). The multiplier β changes the time ratio supplied to the learned flux. The conservative update retains its scheduled time step. Arms 0, 4 and 5 denote β = 1, 0.75 and 1.25 respectively. Time τ is physical time divided by the reference arrival time. A cell has length 1/256.

### Full trajectory and five-frame speed

| File | Meaning |
|---|---|
| [selected/all_motion.csv](selected/all_motion.csv) | 4,956 baseline and intervention frames. Positions `x` are physical coordinates. `ul` and `ur` are fitted left and right states. |
| [selected/all_speed.csv](selected/all_speed.csv) | 4,524 centered windows of five consecutive frames. The slope is a least-squares fit against physical time. |
| [selected/trajectory_segments_new.csv](selected/trajectory_segments_new.csv) | 75 uninterrupted accepted baseline–intervention segments for the selected method. |
| [selected/paired_speed_new.csv](selected/paired_speed_new.csv) | 1,039 paired differences of speed and adjacent-state mean, normalized by A. |

The checker applies the eligible-window count and spread criteria to all 4,956 motion records. It accepts 4,793 frames and reconstructs 3,972 accepted speeds from five-frame position fits. It separately recomputes the segments and paired speed residuals. The reference-calibration table in [metrology](../metrology/) also has 4,956 rows. Its rows are reference times × window widths. The motion table uses times × intervention arms.

### Appendix G.1 and Table XVII

The `common` files contain the late-time records for the original frozen model (`seed=-1`). The method labels are `selected_profile` for the selected-profile extraction of the main figures and `two_affine` for the two-affine extraction. The archive includes rejected windows and uncovered cases.

1. [all_reference_calibration.csv](common/all_reference_calibration.csv) contains the selected-profile reference diagnostics at three window widths. The checker re-evaluates the position, state and search-bound tests. The two-affine calculation uses archived `ref_calibrated` flags.
2. [all_window_fits.csv](common/all_window_fits.csv) contains 11,376 fitted windows. The checker reapplies eligibility for each width (4, 6, 8). RMS divided by A must be at most 0.05 and the jump divided by A at least 0.2. The two-affine file already normalizes RMS and jump. Valid input, successful reference calibration and a fit away from the search bounds are required.
3. At least two of the three widths must be eligible. Across all eligible widths the fitted positions must span at most 0.5 cells and each one-sided state at most 0.08 A, so a third eligible width that disagrees rejects the frame even when two widths agree. The checker takes componentwise medians over the eligible widths and compares them with [all_motion.csv](common/all_motion.csv). Of 1,896 late frames per method it accepts 1,869 and 1,875 respectively.
4. For each of 72 case–Courant–β combinations, both methods must accept the baseline and intervention over consecutive frames in 1.25 ≤ τ ≤ 2. Retain the longest such interval of three or more frames, breaking ties by earliest start. The two exclusions are case 5 at β = 1.25 and case 7 at β = 0.75, both at C = 1.6.
5. Measure the final position difference minus the initial difference, D. Integrate the difference of adjacent-state means by the trapezoidal rule over physical time to obtain I. Express both in cells. Compare with [matched_pairs.csv](common/matched_pairs.csv), using only `mode=joint_method_longest`. The file retains four other historical interval conventions for traceability. The checker uses none of their decisions.

| C | Coverage per method | Same sign, selected profile | Same sign, two affine |
|---|---:|---:|---:|
| 0.4 | 24/24 | 19/24 | 19/24 |
| 0.8 | 24/24 | 18/24 | 16/24 |
| 1.6 | 22/24 | 13/22 | 11/22 |
| All | 70/72 | 50/70 | 46/70 |

The checker compares each of the 140 available signed records and all 24 displayed Table XVII statistics. It computes median absolute discrepancy and median relative discrepancy separately. The latter uses 100 × |D − I| / |D| for each pair. All retained D are nonzero. This statistic is sensitive to small displacements. Endpoint sign agreement gives no guarantee about transient direction or magnitude.

## Figure 5

Case 9 at C = 1.6 has mean 0.25, jump 1 and gap 1/16. Panels a–c use the full selected motion and speed tables. The selected-profile tracked and integrated increments at τ = 2 are +0.19068 and +0.23368 cells for β = 0.75, and −0.16720 and −0.22303 for β = 1.25. At τ = 1.3125 for β = 1.25, an existing lag decreased from 0.29760 to 0.22816 cells. The rebased increment was +0.06944 cells while the integral was −0.058995 cells.

Panels d–e read [case 9 history](../history/case9_cfl1.6.npz) at τ = 1.5 and 2, using arms 0 and 1 (unmodified and uniform weights) and the reference profile. Panel f reads [local oscillations](../transport/local_oscillations.csv), selecting `identity` and `uniform_all_heads`. The uniform-weight intervention is separate from the two β interventions.

## Scope of the check

The calculation starts at fitted parameters for the motion statistics and saved fields for the profiles. It neither trains the network nor reruns the simulation. The [window calibration](../metrology/) is a separate check. The common tracks are compared with archived positions and states to an absolute tolerance of 10⁻⁹. Speed, interval and displacement comparisons use 10⁻⁸ in the reported units, with 10⁻⁶ for the relative-error ratio. Discrete decisions must agree exactly.
