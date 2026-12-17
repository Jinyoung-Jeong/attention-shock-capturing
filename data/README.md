# Data

`samples/` contains one test trajectory per problem for smoke testing. Full
training, validation, and test datasets are supplied as release assets and can
also be regenerated deterministically from the production configurations.

Saved states represent cell averages. The 2D Burgers and shallow-water references
are averaged conservatively from finer WENO-5 grids; the 1D Burgers references at
positive times average the Lax–Hopf solution at eight midpoints per cell (see the
[protocol](../docs/EXPERIMENT_PROTOCOL.md)). Higher-CFL training pairs are
formed by integer temporal subsampling; the reference solvers themselves retain
their stated small internal time steps.
