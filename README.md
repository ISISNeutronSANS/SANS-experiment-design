# SANS Experiment Design

Simulation and optimal experiment design for nonmagnetic Small-Angle Neutron Scattering (SANS) experiments using the SasView ecosystem (`sasmodels` and `sasdata`).

The package implements a HOGBEN-style Fisher information experimental design workflow tailored to pulsed-source / time-of-flight and monochromatic SANS instruments, with defaults configured for the **ISIS LARMOR** instrument.

## Features

- **Forward SANS Simulation (`simulate_nonmagnetic_sans_sasview.py`):**
  - Evaluates analytic `sasmodels` form factors on geometric $Q$ grids.
  - Applies instrumental resolution smearing ($dQ/Q$).
  - Physical calibration factor $K = A_{sample} \cdot d_{sample} \cdot \Delta\Omega \cdot \epsilon$ converting macroscopic cross section ($\text{cm}^{-1}$) to detected counts.
  - Realistic Poisson counting statistics across multiple measurement segments.
  - Exports SasView-compatible ASCII `.dat` tables with rich metadata headers.

- **Fisher Parameter Sensitivity Sweep (`simulate_sans_fisher_sweep.py`):**
  - Sweeps a model parameter over linear or geometric intervals.
  - Calculates partial derivatives using robust central finite differences.
  - Computes channel-wise Poisson Fisher information via discrete channel summation $\sum_k \mathcal{F}_k$.
  - Exports integrated Fisher information curves and per-$Q$ channel sensitivity profiles.

- **HOGBEN-style Optimal Experiment Design (`optimize_sans_experiment_design.py`):**
  - Multi-parameter Fisher information matrices $\mathcal{I}_{ij}$.
  - Discrete beamtime allocation search across candidate instrument configurations.
  - **Solvent Contrast Variation Optimization:** Jointly optimizes beamtime allocations across multiple $H_2O / D_2O$ solvent contrast states.
  - Optimal design criteria:
    - **$D_s$-Optimality (`determinant`):** Minimizes generalized variance $-\ln \det(\Sigma_{target})$ using target covariance submatrices, properly marginalizing over nuisance parameters.
    - **A-Optimality (`a_optimality`):** Minimizes the average target parameter variance $-\operatorname{Tr}(\Sigma_{target})$.
    - **E-Optimality (`e_optimality`):** Minimizes the largest eigenvalue of the target covariance matrix.
  - Generates realistic synthetic multi-configuration datasets for the selected design.

---

## 1. Installation

Install the package in editable mode with development dependencies:

```bash
python -m pip install -e .
```

Or install runtime dependencies via `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Run the automated test suite:

```bash
pytest
```

---

## 2. Instrument & Sample Defaults (ISIS LARMOR)

The default configuration represents the ISIS LARMOR instrument with a standard 1 mm quartz sample cuvette:

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| Instrument | `LARMOR` | Instrument identifier |
| Sample Path Length ($d$) | `0.1 cm` (1 mm) | Sample cuvette thickness |
| Sample Area ($A$) | `0.64 cm^2` (8 mm $\times$ 8 mm) | Illuminated sample area |
| Detector Efficiency ($\epsilon$) | `0.90` (90%) | Neutron detector efficiency |
| Pixel Solid Angle ($\Delta\Omega$) | `4.0e-6 sr` | $(8\text{ mm} / 4000\text{ mm})^2$ |
| $Q$-range | `0.002` to `0.3 A^-1` | Typical single-frame / merged $Q$ coverage |
| Resolution ($dQ/Q$) | `0.10` (10%) | Instrumental Gaussian resolution smearing |

---

## 3. Forward Simulation Example

```bash
python simulate_nonmagnetic_sans_sasview.py \
    --model cylinder \
    --params '{"scale":1.0,"radius":40.0,"length":220.0,"sld":4.0,"sld_solvent":1.0,"background":0.0}' \
    --q-min 0.003 \
    --q-max 0.35 \
    --n-points 220 \
    --segments '300:1.0,1200:0.8' \
    --background 3e-4 \
    --seed 42 \
    --output cylinder_simulated.dat \
    --plot
```

This writes `cylinder_simulated.dat` with self-describing provenance headers and optionally saves `simulated_nonmagnetic_sans.png`.

---

## 4. Fisher Sensitivity Sweep Example

```bash
python simulate_sans_fisher_sweep.py \
    --model sphere \
    --params '{"scale":1.0,"radius":60.0,"sld":3.0,"sld_solvent":1.0,"background":0.0}' \
    --sweep-param radius \
    --sweep-min 20 \
    --sweep-max 140 \
    --sweep-n 30 \
    --segments '300:1.0,1200:0.8' \
    --output-prefix sphere_radius_fisher \
    --plot
```

Outputs:
- `sphere_radius_fisher_summary.dat`: swept parameter, total discrete Fisher information, total sensitivity.
- `sphere_radius_fisher_qcurve.dat`: channel $Q$, Fisher information per channel, cumulative information fraction, $I(q)$, $\partial I/\partial\theta$, incident monitor counts.
- `sphere_radius_fisher.png`: summary plots if `--plot` is enabled.

---

## 5. Experiment Design Optimization

### Multi-Configuration Allocation Search

```bash
python optimize_sans_experiment_design.py \
    --model sphere \
    --params '{"scale":1.0,"radius":60.0,"sld":3.0,"sld_solvent":1.0,"background":0.0}' \
    --fisher-params radius,sld \
    --target-params radius,sld \
    --total-time 1800 \
    --allocation-steps 12 \
    --metric determinant \
    --output-prefix sphere_design \
    --plot
```

### Contrast Variation Optimization

Optimize beamtime allocation across multiple solvent contrast states ($H_2O / D_2O$ fractions):

```bash
python optimize_sans_experiment_design.py \
    --model core_shell_sphere \
    --params '{"scale":1.0,"radius":45.0,"thickness":20.0,"sld_core":3.5,"sld_shell":1.5,"sld_solvent":6.36,"background":0.0}' \
    --fisher-params radius,thickness,sld_core \
    --target-params radius,thickness \
    --contrast-d2o-fractions "0.0, 0.5, 1.0" \
    --total-time 1800 \
    --allocation-steps 12 \
    --metric determinant \
    --output-prefix core_shell_contrast_design
```

Outputs:
- `<prefix>_allocation_summary.dat`: candidate allocations, dwell times, and estimated uncertainties.
- `<prefix>_best_fisher.dat`: Fisher matrix for the selected optimal design.
- `<prefix>_best_covariance.dat`: regularized parameter covariance matrix $\Sigma = \mathcal{I}^{-1}$.
- `<prefix>_best_design.json`: structured metadata report with optimal dwell times and estimated parameter standard errors.
- `<prefix>_best_simulated.dat`: realistic synthetic SANS dataset for the optimal design.
