# Linking State Transport to Shock Motion Using a Conservative Learned Flux

## Research question

How does the aggregation of surrounding states used to represent a shock connect
wave-mediated state transport to changes in the states adjacent to the shock
and its subsequent motion?

The setting is a one-dimensional inviscid Burgers rarefaction–shock interaction.
Characteristics and the Rankine–Hugoniot relation supply the physical reference.
A frozen conservative learned flux supplies an observable, modifiable
information-aggregation calculation.

## Representative evidence

![Four panels compare rarefaction arrival, adjacent states, speed, and departure from the initial straight trajectory between the learned calculation and the reference.](assets/figure-02.svg)

**Arrival changes motion.** Figure 2 follows an initial shock velocity of 0.25,
an initial jump of 1, and an initial separation of 1/16 at target Courant number
1.6. The rarefaction changes the adjacent state and the shock speed. The initial
constant-speed motion is the comparison for accumulated displacement.

For representative Case 9 at target Courant number 1.6, baseline travel is
3.56904 cells from tracking and 3.52676 cells from the adjacent-state integral,
a gap of 1.18% relative to tracked travel (Table XXV). This is a state–motion
consistency check, not a percentage improvement over another solver.

**Small intervention effects have a narrower interpretation.** Across the
accepted comparisons, tracked and state-integrated additional displacements
share a sign in 50/70 cases with the selected-profile extraction and 46/70 with
the two-affine extraction. At target Courant number 1.6 the counts are 13/22
and 11/22. These are additional displacements under modified transport inputs,
not errors in the baseline shock travel. The extraction method matters.

![Four panels show the input field, attention weights, central flux response, and even flux response at the same supplied input. Learned and reference response curves differ.](assets/figure-04.svg)

**Selection is not physical response accuracy.** Figure 4 pairs attention
weights with actual flux responses at identical inputs. None of the 216
local-perturbation conditions (72 at each target Courant number) meets the joint 25% criterion; the median central
relative response error is 0.975 at target Courant number 1.6. Attention weights
describe how candidates are selected; signed influence also depends on the
projected values and direct query contribution.

These statements summarize the current study's Figure 2, Section 5.3 and
Appendix G.1, and Section 5.2/Appendix D.6, respectively. The two figure assets
are supplied author figures, copied without redrawing or changing their data.

## Study-to-code map

| Material | Available entry | What it reproduces |
|---|---|---|
| Conservative learned-flux implementation | [`src/transport_attention_fv/`](../src/transport_attention_fv) | Public model and finite-volume machinery |
| Original frozen 1D model | [`checkpoints/samples/burgers_1d_frozen_paper.pt`](../checkpoints/samples/burgers_1d_frozen_paper.pt) | Inference from the converted original checkpoint |
| General diagnostics on that checkpoint | [Frozen-model command](REPRODUCIBILITY.md#attention-and-physical-diagnostics) | Public diagnostics on production test data; not the complete current interaction protocol |
| Three-seed benchmark and controls | [Reproduction guide](REPRODUCIBILITY.md), [release assets](RELEASE_ASSETS.md), [CSV index](../results/INDEX.md) | The earlier benchmark release, including 2D scalar Burgers and shallow-water extensions |
| Interaction data, Fig. 1–12 and Tables I–XXV | [Data and code index](../study/README.md) | Numerical inputs, data checks and optional replay paths |
| Calibration, including rejected windows | [Appendix C](../study/metrology/README.md) | Synthetic and reference gates, original search settings and selected-profile fits |
| Intervention signs and perturbation responses | [Motion](../study/motion/README.md) and [responses](../study/response/README.md) | Joint intervals, response scores and the Table XX rounding note |

The original model and the separately trained seeds must not be mixed when
reproducing a reported result. The original training seed was not recorded;
the released frozen checkpoint allows inference but cannot reconstruct that
unrecorded training initialization.

## What the evidence does not establish

- Conservation comes from sharing a face flux in the finite-volume update.
  It does not, by itself, establish accurate transport or front motion.
- The frozen model is studied at specified resolutions and time steps;
  convergence under refinement and general stability are not established.
- Attention weights are not signed input-to-flux sensitivities.
- Better front-position accuracy in a specified comparison is not a claim of
  uniformly better field accuracy or superiority over classical solvers.

## Start with a runnable check

From the repository root, with Python 3.10+ and NumPy:

```bash
python -I -B study/verify.py
```

This checks the SHA-256 of every file and recomputes the measurements behind
the figures and tables without loading a model. To check the installed package
on the CPU, follow [installation](../README.md#installation) and run
`python scripts/smoke_test.py`. That check uses the three primary sample
checkpoints of the earlier benchmark, not the frozen model of this study; to
rerun the frozen model, use [the replay](../study/history/README.md#optional-model-replay).

[Repository](../README.md) | [Reproduction guide](REPRODUCIBILITY.md) | [Result index](../results/INDEX.md)
