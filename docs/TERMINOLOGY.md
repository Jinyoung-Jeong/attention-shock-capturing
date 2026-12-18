# Manuscript terminology

Public names follow the manuscript. The first table lists the terms of the
learned flux (Sec. 3), the second the interventions and controls, and the third
the terms used to measure states and front motion. Where the code uses another
name, it is given in backticks.

## Learned flux

| Term | Meaning |
|---|---|
| conservative learned flux | Step-averaged face flux computed once at each interface and applied with opposite signs to the two adjacent cells, so the total is conserved (Sec. 3.1, Eq. 5) |
| frozen learned model | The original trained model, used without retraining in every interaction calculation (Sec. 3.3); `burgers_1d_frozen_paper.pt`, with variant `primary`, selection `frozen paper checkpoint` and no seed |
| candidate cells | The six cells i−2 to i+3 around interface i+1/2 whose states form the keys and values (Eq. 12) |
| position d<sub>j</sub> | Candidate-cell center relative to the interface, in cell widths: −2.5 to 2.5 (Eq. 14); `position` |
| alignment value a<sub>j</sub> | a<sub>j</sub> = d<sub>j</sub> + ν̄: the candidate's offset from the departure point of the backward characteristic estimated from the interface mean state (Eq. 16); `alignment` |
| attention weights | Weights of each of the four heads over the six candidates. They depend on the state and the time step and are not signed physical flux contributions |

## Interventions and controls

| Term | Meaning |
|---|---|
| transport input λ<sub>in</sub> = βλ | Ratio supplied to the flux in a transport-input intervention (β = 0.75 or 1.25); the update keeps λ. Arms 4 and 5 of the stored histories |
| uniform weights | Each head's weights on the frozen model set to 1/6, projected values kept (arm 1) |
| zero context | Weighted context removed, query-to-decoder path kept (arm 2) |
| frozen initial weights | Weights stored at the initial time and reused on the same faces, heads and candidates while values and queries update (arm 3) |
| controls trained from initialization | Full attention, uniform aggregation and an ordered-stencil MLP, each trained with seeds 2027–2029 (Appendices B.3 and G.4); variants `primary`, `uniform` and `ordered_stencil_mlp`, selection `best_large_step`. The full-attention controls share the variant `primary` with the frozen model; `selection` and `seed` tell them apart |
| repeated realizations | Two further full-attention models, seeds 2027 and 2028, trained under the nominal protocol and used for the repeated main-figure diagnostics (Appendices B.3 and G.5); analysed at their terminal checkpoints and distinct from the controls with the same seeds |

## States and front motion

| Term | Meaning |
|---|---|
| λ = Δt/Δx | Time-to-space step ratio supplied to the flux and used by the update |
| target Courant number | Label of a condition group: 0.4, 0.8 or 1.6. Updates use the actual time step, the final time divided by a step count rounded up to a multiple of four, so the initial Courant numbers lie in 0.385–0.400, 0.714–0.800 and 1.250–1.600 |
| signed local Courant number ν̄ and transport scale R | ν̄ = λū at an interface, with ū the mean of the two neighbouring cell averages (Eq. 9); R = \|ν̄\| is the transport distance relative to the cell width (Eq. 10) |
| weighted upstream distance | Weight-averaged candidate distance measured upstream from the interface (Eq. 23), compared with the mean-state transport scale (Eq. 24) |
| arrival time t<sub>a</sub> | Time at which the leading edge of the rarefaction reaches the shock, t<sub>a</sub> = 2g/A; the final time is T = 2t<sub>a</sub> |
| adjacent states u<sub>L</sub>, u<sub>R</sub> | States immediately to the left and right of the shock, fitted at the tracked front |
| selected-profile and two-affine extractions | The two front-extraction methods compared in the study (Appendices C and G.1) |
| additional displacement | Change in front separation from the unmodified learned calculation over the longest interval within t/t<sub>a</sub> = 1.25–2 that both front extractions accept (it starts after 1.25 in 42 of the 70 comparisons), compared with the time integral of the change in the adjacent-state mean |

The Python package is named `transport_attention_fv`. Module and identifier names
omit historical project names and personal directory labels. Code and file names
keep the abbreviation `cfl` (for example `target_cfl` and `case9_cfl1.6.npz`);
each data guide says which quantity a `cfl` field holds. Archived files of the time-input controls keep their labels A, B
and C, defined in [`study/response`](../study/response/README.md). No
compatibility alias changes the numerical model.
