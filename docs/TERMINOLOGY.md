# Manuscript terminology

Public names follow the manuscripts. The first table uses the method paper's terms
([arXiv:2609.13531](https://arxiv.org/abs/2609.13531)).

| Public term or identifier | Meaning |
|---|---|
| CFL-conditioned attention flux | Learned shared face-flux model used by the primary method |
| candidate cell | A cell whose features may contribute to a face flux |
| relative offset | Candidate-cell center measured from the queried face, in cell widths |
| transport reach | Travel distance during one update, normalized by cell width |
| transport alignment | Candidate offset shifted by the signed local transport reach |
| attention weights | State- and CFL-dependent candidate-selection weights |
| shared face flux | One numerical flux applied with opposite signs to adjacent cells |
| ordered-stencil MLP | Fixed left-to-right concatenation control without attention heads |

## Interaction study

The rarefaction–shock interaction study adds these terms.

| Term | Meaning |
|---|---|
| λ = Δt/Δx | Time-to-space step ratio supplied to the flux and used by the update |
| target Courant number | Label of a condition group: 0.4, 0.8 or 1.6. Updates use the actual time step, the final time divided by a step count rounded up to a multiple of four, so the initial Courant numbers lie in 0.385–0.400, 0.714–0.800 and 1.250–1.600 |
| signed local Courant number ν̄ (transport scale) | ν̄ = λū at an interface, with ū the mean of the two neighbouring cell averages: the displacement estimated from the local mean velocity, in cell widths. Its magnitude R = \|ν̄\| corresponds to the transport reach above |
| transport input λ<sub>in</sub> = βλ | Ratio supplied to the flux in an input-scale intervention (β = 0.75 or 1.25); the update keeps λ |
| arrival time t<sub>a</sub> | Time at which the leading edge of the rarefaction reaches the shock, t<sub>a</sub> = 2g/A; the final time is T = 2t<sub>a</sub> |
| adjacent states u<sub>L</sub>, u<sub>R</sub> | States immediately to the left and right of the shock, fitted at the tracked front |
| selected-profile and two-affine extractions | The two front-extraction methods compared in the study (Appendices C and G.1) |
| additional displacement | Change in front separation from the unmodified learned calculation over the longest interval within t/t<sub>a</sub> = 1.25–2 that both front extractions accept (it starts after 1.25 in 42 of the 70 comparisons), compared with the time integral of the change in the adjacent-state mean |

The Python package is named `transport_attention_fv`. Module and identifier names
omit historical project names, personal directory labels and manuscript revision
names. Archived files of the time controls keep their labels A, B and C, defined in
[`study/response`](../study/response/README.md). No compatibility alias changes the numerical model.
