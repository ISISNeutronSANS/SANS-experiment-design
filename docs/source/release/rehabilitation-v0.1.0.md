# Release Notes: SANS Experiment Design v0.1.0

- Added ISIS LARMOR instrument defaults with physical sample geometry ($1\text{ mm}$ path length, $8\times 8\text{ mm}^2$ area, $0.90$ detector efficiency, $4\times 10^{-6}\text{ sr}$ solid angle per pixel).
- Corrected Fisher information calculations to use discrete Poisson counting channel summation, replacing trapezoidal grid integration.
- Incorporated physical calibration factor $K = A \cdot d \cdot \Delta\Omega \cdot \epsilon$ into forward simulations and Fisher matrices, restoring realistic parameter uncertainty estimates ($\sigma_R \sim 0.1$ to $1.0\ \text{\AA}$).
- Enhanced optimal experiment design to support true $D_s$-optimality on target parameter covariance submatrices, properly marginalizing over nuisance parameters.
- Extended the optimization framework to optionally optimize solvent contrast variation across multiple $H_2O / D_2O$ ratios.
- Enabled instrumental Gaussian resolution smearing ($dQ/Q$) in theoretical model evaluations.
- Made numerical differentiation robust to negative scattering length densities and contrasts.
- Established a modular Python package `sans_experiment_design` with standard `pyproject.toml` configuration and an automated 18-test test suite.
- Removed outdated and extraneous reflectometry prototype script.
- Added self-describing metadata provenance headers to exported ASCII data tables.
