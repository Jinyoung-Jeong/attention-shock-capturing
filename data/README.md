# Data

`samples/` contains one 1D Burgers test trajectory for the smoke test. The full
1D training, validation and test datasets are attached to release v0.1.0 (see
[release assets](../docs/RELEASE_ASSETS.md)) and can also be regenerated
deterministically from the production configuration.

Saved states represent cell averages. References at positive times average the
Lax–Oleinik solution at eight midpoints per cell, and pairs at larger nominal
Courant numbers are formed by integer strides in time (Appendix B.2).
