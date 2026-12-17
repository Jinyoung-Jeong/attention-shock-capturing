# Data

`samples/` contains one 1D Burgers test trajectory for the smoke test. The full
1D training, validation and test datasets are attached to release v0.1.0 (see
[release assets](../docs/RELEASE_ASSETS.md)) and can also be regenerated
deterministically from the production configuration.

Saved states represent cell averages. References at positive times average the
Lax–Hopf solution at eight midpoints per cell. Higher-CFL training pairs are
formed by integer temporal subsampling.
