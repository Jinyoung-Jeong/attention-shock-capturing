# Appendix C · Front measurement and calibration

The archived cell averages let readers test how a moving shock was located, how its one-sided states were estimated and which windows failed the calibration. All 66 rejected windows remain in the tables. The fitting routines in [check_windows.py](check_windows.py) use analytical information to localize and calibrate the fit. This experiment therefore does not test whether a model can find a previously unknown shock on its own.

## Check the records

From the repository root, choose one command. Each reads the study files without changing them. The first uses the Python standard library. The three refit modes also require NumPy. None of the commands starts a neural-network rollout.

```sh
python -I -B study/metrology/check_windows.py
python -I -B study/metrology/check_windows.py --example
python -I -B study/metrology/check_windows.py --refit
python -I -B study/metrology/check_windows.py --refit-motion
```

| Mode | Input and result |
|---|---|
| Default | Verify the 36 history files against [history_sha256.json](history_sha256.json). Recompute the position and state gates from each archived error pair, compare the resulting flags, and print the maximum errors over all trials. |
| `--example` | Refit case 9 at nominal C = 1.6. Reconstruct 99 reference windows. Check the selected fits for three arms at 33 times and the five-frame speeds at 29 times per arm. The archive accepts 97 of 99 front measurements and 80 of 87 speed estimates. |
| `--refit` | Regenerate the synthetic cell averages and refit every synthetic and reference window. This adds the search-bound gate, which has no separate column in the two archived CSV files. |
| `--refit-motion` | Also refit the selected front and recover the speed from all three arms of every history. Compare eligibility counts and acceptance flags by key. Report maximum differences in the accepted estimates. This is the longest check, about three minutes on a CPU. |

A mismatch in an acceptance decision causes a nonzero exit. Continuous values can differ slightly with numerical libraries, especially for nearly tied candidate fits. Inspect the reported maxima separately. A successful check concerns the decisions and counts, without requiring bitwise equality of the continuous fitted quantities.

## Calibration tables

| Input | Row key | Accepted | Rejected |
|---|---|---:|---:|
| [synthetic_kink.csv](synthetic_kink.csv) | nx, phase, slope, kink_distance, width | 1,278 / 1,296 | 18 |
| [all_reference.csv](all_reference.csv) | case, cfl, index, width | 4,908 / 4,956 | 48 |

- Synthetic fronts use 128, 256 and 512 cells, 16 phases from 0.03 to 0.97 cell, left slopes 0, 2 and 8, bend distances 0, 1.5 and 3.5 cells, and half-widths 4, 6 and 8 cells. The left and right traces are 0.75 and −0.25. The accepted counts by grid are 420, 426 and 432. The largest errors of **all** trials, including failures, are 0.05052 cell and 0.08285345 times the jump amplitude A.
- Reference fields use the `times` and `reference` arrays in [the histories](../history/). The zero-based case index runs through the Cartesian product of mean values (−0.25, 0, 0.25), amplitudes (1, 2) and initial gaps (1/32, 1/16), with gap varying fastest. Arrival time is twice the gap divided by A. The column `tau` is time divided by arrival time. The 1,652 saved times across 12 cases and three schedules give three calibration widths per time. At nominal C = 0.4, 0.8 and 1.6 the accepted counts are 2,721/2,748, 1,412/1,428 and 775/780.
- `position_error` is absolute position error in cells. `trace_error` is the larger absolute trace error divided by A. The limits are 0.2 cell and 0.04 respectively, both inclusive. The stored flags are `passes` and `calibrated`. For these tables the two error gates reproduce the flags. The search also rejects an offset whose absolute value exceeds 1.975 cells.

## Numerical search

1. Find the largest downward jump within 0.06 domain lengths of the analytical front and center the candidate window at that face. Use the cell averages of the 2w included cells, where w is the half-width.
2. For each trial discontinuity, integrate the linear branches over each cell. Fit four coefficients by a pseudoinverse. One family has two affine branches. In the other, the left branch levels off at a free bend before the discontinuity. The trace values and the shock speed are unconstrained by the analytical solution during fitting.
3. Test 39 offsets from −1.9 to 1.9 cells. For the free bend test 25 positions from the left window edge to each front. Keep the five smallest mean squared errors. Refine the front on scales 0.12, 0.04, 0.012, 0.004, 0.0012, 0.0004 and 0.00012 cells and the free bend on twice those scales. Clip front offsets to ±1.999 cells and the bend to the region between the left edge and the fitted discontinuity.
4. Minimize `n log(max(MSE, floor)) + p log(n)`, with n = 2w, p = 5 or 6 and `floor = (1e-4 * max(range(u), 1e-8))²` over the full current profile. Ties select the two-affine model.
5. On simulated states, a window width is eligible when its reference window is calibrated and its fit is interior, with RMS residual at most 0.05A and a fitted downward jump of at least 0.2A. A frame is accepted when at least two of the three widths are eligible and, across all eligible widths, the fitted positions span at most 0.5 cell and each one-sided state spans at most 0.08A. A third eligible width that disagrees therefore rejects the frame even when two widths agree. The accepted estimate is the componentwise median over the eligible widths. Regress position against physical time across five consecutive accepted frames for the speed.

The corresponding [front table](../motion/selected/all_motion.csv) has **4,956 measurements** because each saved time has three arms (baseline 0 and transport-input scalings 4 and 5). The reference table has the same row count because it has **three widths** per time. These denominators have distinct meanings. The archived acceptance totals are 4,793/4,956 fronts and 3,972/4,524 [speed estimates](../motion/selected/all_speed.csv). The common-interval direction comparison also uses a separately fitted two-affine estimator. The selected-estimator replay alone cannot establish that comparison.

## Provenance

[metrology.json](metrology.json) preserves the original synthetic summary under `synthetic`. [all_summary.json](all_summary.json) preserves `reference_tests` and `reference_passes`. Its historical label “Exploratory local fit” describes the development run from which the study adopted the selected estimator. The comparison with a preliminary estimator and the elapsed time in that file are historical metadata. The calibration counts in Appendix C use the selected estimator. The archived CSV and JSON files retain their original bytes.

The portable implementation combines the search, complexity penalty and synthetic data generator. It removes the original research directory dependencies and import-time file writes. The following SHA-256 values identify the original scripts from which these steps were adapted.

| Source name | Role | Original SHA-256 |
|---|---|---|
| `audit_results.py` | Geometry, fit, reference and motion gates | `2f7ab73776f28898fce6e5bea15ce4b1efc1e9032cd826661dffdede9d5437ea` |
| `selected_metrology.py` | Model selection | `01cc16cd05b91fc92a6886352db11ea19dddd4253a6125a890e0f3d2d96fe163` |
| `final_metrology.py` | Synthetic fronts and trial grid | `4046e1f6ce94d4e5106021e47d3bf5eea7fa82a917a53950655248cf5c29c3cd` |
