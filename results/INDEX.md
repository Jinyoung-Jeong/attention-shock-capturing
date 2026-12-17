# Result-file index

These files belong to the method study's benchmark (release v0.1.0). The
interaction study's data and checks start at [`study/`](../study/README.md).

## Main-text evidence

| File | Reported quantity |
|---|---|
| `main/performance_three_seed.csv` | Accuracy, completion, conservation, work, and wall-clock summaries |
| `main/performance_by_seed.csv` | Seed-level values underlying the aggregate |
| `main/attention_reach_aggregate.csv` | CFL-resolved physical-reach/attention-reach relation |
| `main/attention_region_stats_aggregate.csv` | Shock-versus-smooth attention statistics |
| `main/fixed_checkpoint_interventions.csv` | Inference-time mechanism interventions |
| `main/retrained_mechanism_controls.csv` | CFL-blind and uniform-attention retraining controls |

## Appendix evidence

| File group | Reported quantity |
|---|---|
| `head_*` | Functional head alignment and single-head interventions |
| `ordered_stencil_mlp_*` | Parameter-matched non-attention control |
| `generalization_*` | Grid, initial-condition-family, and rollout-horizon transfer |
| `smooth_convergence_*` | Smooth-solution resolution study |
| `classical_convergence_reported.csv` | Separate ENO-3/WENO-5 pre-shock reconstruction check |
| `paper_*` | Frozen 1D checkpoint consistency, shock-speed, rarefaction, and attention diagnostics |
| `reference_audit_*` | Twofold reference-grid self-convergence audits |

`main/fixed_checkpoint_interventions.csv` applies the `cfl_blind` switch of
[`models.py`](../src/transport_attention_fv/models.py) to the trained checkpoints at
inference. The switch removes the time ratio from the query and the characteristic
alignment. In the 1D Burgers and shallow-water models it also zeroes the local
Courant numbers (λ times the candidate wave speeds) in the keys and values, so the
flux no longer depends on Δt. In the 2D Burgers model the keys and values keep
λβu, so the flux still depends on Δt and the 2D `cfl_blind` row removes the
time-step information only in part. The retrained CFL-blind controls in
`main/retrained_mechanism_controls.csv` are 1D Burgers only.

The `cfl_blind_full` switch removes the time ratio from every input of all
three attention models, the 2D keys and values included. In the 1D Burgers and
shallow-water models it is the same computation as `cfl_blind`, so 1D rows under
either name describe one experiment. `scripts/diagnose.py` reports both. The 2D row of
`main/fixed_checkpoint_interventions.csv` was produced with `cfl_blind` and has
not been rerun with `cfl_blind_full`; that rerun needs the 2D test data and the
three released 2D checkpoints.

Errors named `median_l2_successful` are conditioned on completed rollouts and
must be interpreted together with `success_rate`. CFL 2.4 and 2.8 are
evaluation-only stress tests rather than trained operating points.
