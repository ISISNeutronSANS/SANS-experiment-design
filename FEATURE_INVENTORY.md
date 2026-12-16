# Feature Inventory and Status Catalog

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Pre-Implementation Baseline  

---

## 1. Classification Taxonomy

In accordance with `REHABILITATION.md`, all implemented and documented features are categorized using the following five classifications (classifications may overlap):

- **`IMPLEMENTED`**: Evidence of concrete implementation exists in the codebase.
- **`PARTIAL`**: Functionality is incomplete, truncated, or lacks necessary operational components.
- **`UNVERIFIED`**: Correctness, numerical convergence, or scientific validity has not been established by automated tests.
- **`DEFECTIVE`**: A specific functional, mathematical, or scientific defect is proven by code inspection or mathematical analysis.
- **`UNCLEAR`**: Intended behaviour, specification, or interface cannot be definitively established.

---

## 2. Feature Inventory by Component

### Component A: Forward Simulation (`simulate_nonmagnetic_sans_sasview.py`)

| Feature / Symbol | Line(s) | Status | Assessment & Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `InstrumentConfig` | L21–30 | `IMPLEMENTED`, `PARTIAL` | Dataclass defining instrument settings. Missing sample geometry (thickness, area), detector distance, and absolute solid angle calibration. |
| `TimeSegment` | L33–36 | `IMPLEMENTED`, `UNVERIFIED` | Simple dataclass for measurement segment duration and monitor scale. Validated only by trivial script execution. |
| `build_q_grid` | L38–41 | `IMPLEMENTED`, `PARTIAL` | Geometric $Q$ spacing via `np.geomspace`. Fails to validate $q_{min} < q_{max}$ or positive bounds. |
| `flux_profile` | L43–54 | `DEFECTIVE`, `PARTIAL` | Toy Gaussian flux shape in $Q$-space. Normalization uses arithmetic mean across geometric indices (`profile / np.mean(profile)`), causing grid-density-dependent flux weighting. Not physical for TOF or reactor instruments. |
| `evaluate_model` | L56–63 | `DEFECTIVE`, `UNVERIFIED` | Evaluates SasView model via `DirectModel`. Passes un-smeared $Q$ array without instrumental resolution ($dQ/Q$); ignores `config.dq_over_q`. |
| `simulate_counts` | L65–98 | `DEFECTIVE`, `UNVERIFIED` | Computes Poisson counts. **Defect:** Multiplies cross-section ($\text{cm}^{-1}$) directly by incident flux, omitting sample volume $V$ and detector solid angle $\Delta\Omega$ ($K \equiv 1\ \text{cm}$). Detected counts are overstated by $10^5$–$10^7$. Uses reflectometry variable name `total_reflected`. Does not subtract background from $I_{obs}$. |
| `to_data1d` | L100–107 | `IMPLEMENTED`, `PARTIAL` | Builds `sasdata.Data1D` object with `dx = q * config.dq_over_q`. Smearing is assigned retroactively to data but was never applied during model calculation. |
| `save_ascii` | L109–120 | `IMPLEMENTED`, `PARTIAL` | Writes 5-column ASCII table (`q`, `I`, `dI`, `I_theory`, `incident`). Lacks metadata header (model, parameters, units, seed, git hash, timestamp). |
| `parse_segments` | L122–136 | `IMPLEMENTED`, `UNVERIFIED` | Parses `seconds:monitor_scale` string. Basic parsing works; lacks bounds checking for negative times or non-numeric inputs. |
| CLI Interface | L138–187 | `IMPLEMENTED`, `UNVERIFIED` | Standard `argparse` entry point. Handles arguments and produces ASCII table and optional PNG plot. No automated tests exist. |

---

### Component B: 1D Parameter Sensitivity Sweep (`simulate_sans_fisher_sweep.py`)

| Feature / Symbol | Line(s) | Status | Assessment & Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `expected_incident_counts` | L24–33 | `IMPLEMENTED`, `UNVERIFIED` | Sums incident flux across time segments per $Q$ bin. Inherits the defective grid-dependent `flux_profile` normalization. |
| `finite_difference_step` | L35–38 | `DEFECTIVE` | Selects step $h = \max(|\theta| \cdot \epsilon_{frac}, \epsilon_{abs})$. Step choice is symmetric, but downstream usage clamps to positive values. |
| `model_with_param` | L40–49 | `IMPLEMENTED`, `UNVERIFIED` | Re-evaluates model with one modified parameter. Evaluates model un-smeared ($dQ=0$). |
| `fisher_density_poisson` | L51–58 | `IMPLEMENTED`, `UNVERIFIED` | Computes local channel Fisher density $\text{incident} \cdot (\partial I/\partial\theta)^2 / (I + \text{bkg})$. Computation is mathematically valid per channel, but downstream treatment integrates over $dq$. |
| `sweep_values` | L60–67 | `IMPLEMENTED`, `UNVERIFIED` | Generates linear or log parameter grid. Fails if $v_{min} \ge v_{max}$. |
| Finite difference clamping | L136–138 | `DEFECTIVE` | Uses `max(theta - h, 1e-12)` for backward step. **Defect:** If parameter is negative, zero, or close to zero, backward step is clamped to $10^{-12}$, producing an invalid asymmetric gradient. |
| Fisher integration | L140 | `DEFECTIVE` | Integrates channel Fisher density using `np.trapezoid(fisher_q, q)`. **Defect:** Fisher information of independent counting bins must be summed ($\sum_k F_k$), not integrated over $dq$ ($\int F(q) dq$). Multiplies Fisher information by $\text{\AA}^{-1}$. |
| Sensitivity integral | L142–144 | `PARTIAL`, `UNCLEAR` | Integrates $|dI/d\theta| / \sigma_I$ over $Q$ via trapezoid. Heuristic metric; physical meaning and dimensional units are unclear. |
| Summary & Q-curve export | L156–181 | `IMPLEMENTED`, `PARTIAL` | Exports `*_summary.dat` and `*_qcurve.dat`. Hardcoded formatting, lacks metadata provenance. |
| Sweep CLI & Plotting | L69–211 | `IMPLEMENTED`, `UNVERIFIED` | CLI wrapper and two-panel Matplotlib plot generation. |

---

### Component C: Multi-Parameter Experiment Design Optimizer (`optimize_sans_experiment_design.py`)

| Feature / Symbol | Line(s) | Status | Assessment & Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `MeasurementConfig` | L24–28 | `IMPLEMENTED`, `UNVERIFIED` | Frozen dataclass combining configuration name, instrument config, and monitor scale. |
| `default_design_configs` | L35–64 | `IMPLEMENTED`, `PARTIAL` | Constructs two configurations: `low_q` ($q_{min}$ to $\sqrt{q_{min} q_{max}}$) and `high_q` ($\sqrt{q_{min} q_{max}}$ to $q_{max}$). Toy split; does not represent physical instrument configurations (e.g. collimation lengths, detector distances, wavelength bands). |
| `parse_design_configs` | L66–99 | `IMPLEMENTED`, `PARTIAL` | Parses JSON configuration list. Basic parsing supported; lacks validation of overlapping or disjoint $Q$ ranges. |
| `parameter_derivatives` | L129–153 | `DEFECTIVE` | Finite-difference gradient for arbitrary parameter vector. **Defect:** Clamps `value - step` to `1e-12`, corrupting derivatives for negative or zero parameters (e.g., negative SLD contrast or background). |
| `fisher_matrix_for_config` | L155–181 | `DEFECTIVE` | Evaluates Fisher information matrix for a measurement configuration. **Defects:** (1) Calls `simulate_counts` with `seed=0` generating Poisson noise solely to extract incident counts. (2) Uses `np.trapezoid(fisher_density, q, axis=2)` instead of discrete summation, corrupting Fisher matrix units and uncertainty scaling. |
| `compositions` | L183–192 | `IMPLEMENTED`, `PARTIAL` | Generates integer compositions for discrete allocation search. Combinatorial complexity $\binom{S+K-1}{K-1}$ grows factorially; lacks branch-and-bound or continuous optimization. |
| `covariance_from_fisher` | L194–198 | `DEFECTIVE`, `PARTIAL` | Inverts regularized Fisher matrix using `np.linalg.pinv(fisher + ridge * I)`. **Defect:** Constant scalar ridge ($10^{-12}$) is not scale-invariant across parameters with differing physical units (e.g., $\text{\AA}$ vs. $10^{-6} \text{\AA}^{-2}$). |
| `score_design` (D-optimality) | L213–219 | `DEFECTIVE` | Computes score for `metric == "determinant"`. **Defect:** Takes `slogdet(target_fisher)` where `target_fisher = fisher[target, target]`. When `target_params` is a subset of `fisher_params`, this completely ignores correlations with nuisance parameters, violating $D_s$-optimality. |
| `score_design` (A-optimality) | L220–221 | `IMPLEMENTED`, `UNVERIFIED` | Computes $-\text{Tr}(\Sigma_{target})$. Correctly inverts full Fisher matrix first, properly accounting for nuisance parameter uncertainty. |
| `score_design` (E-optimality) | L222–224 | `DEFECTIVE`, `UNVERIFIED` | Computes $\min \lambda(F_{target})$. Defective for parameter subsets for the same reason as D-optimality (ignores nuisance parameter covariance). |
| `optimise_allocations` | L228–290 | `IMPLEMENTED`, `PARTIAL` | Searches over candidate allocations. Linearity of Fisher matrix with dwell time is exploited, but exhaustive search is computationally limited. |
| `simulate_best_data` | L292–322 | `IMPLEMENTED`, `PARTIAL` | Generates concatenated synthetic SANS dataset for optimal design. Concatenates blocks without stitching or accounting for overlapping detector regions. |
| Output Writers & CLI | L324–499 | `IMPLEMENTED`, `PARTIAL` | Exports summary tables, matrices, JSON reports, and plots. Lacks comprehensive provenance headers. |

---

### Component D: Legacy Reflectometry Script (`simulate_Fisherinformation_Jos_SANS.py`)

| Feature / Symbol | Line(s) | Status | Assessment & Supporting Evidence |
| :--- | :--- | :--- | :--- |
| `simulate_magnetic` | L7–59 | `DEFECTIVE`, `UNCLEAR` | Reflectometry simulation for 4 spin states (`mm`, `mp`, `pm`, `pp`). Hardcoded references to non-existent OFFSPEC direct beam files. Cannot be imported due to unlisted `refnx`/`refl1d` dependencies. |
| `simulate` | L61–134 | `DEFECTIVE`, `UNCLEAR` | Angular reflectivity simulation loop. Entirely unrelated to SANS. |
| `_run_experiment` | L136–198 | `DEFECTIVE`, `UNCLEAR` | Simulates neutron reflectometry instrument kinematics ($Q = 4\pi\sin\theta/\lambda$). Refers to missing direct beam file. |
| `reflectivity` | L200–235 | `DEFECTIVE`, `UNCLEAR` | Refl1D / refnx reflectivity calculator. |
| `refl1d_experiment` | L237–267 | `DEFECTIVE`, `UNCLEAR` | Configures Refl1D `QProbe` and `PolarizedQProbe`. Completely outside the SANS scope. |

---

## 3. Capabilities Gap Analysis

The following critical scientific and functional capabilities are currently **MISSING** from the repository:

1. **Automated Verification Harness:** Zero automated unit, regression, or validation tests exist.
2. **Instrumental Resolution Smearing:** SANS instruments have finite wavelength spread ($\Delta\lambda/\lambda$) and angular collimation divergence, producing 10–20% $dQ/Q$ smearing that dramatically dampens high-$Q$ oscillations. Completely omitted from simulation.
3. **Absolute Calibration Prefactor:** Conversion between macroscopic scattering cross-section $\frac{d\Sigma}{d\Omega}(q)$ in $\text{cm}^{-1}$ and detector count rate via sample volume ($A \cdot d$), solid angle $\Delta\Omega(q)$, and detector efficiency $\epsilon(q)$.
4. **Buffer & Background Subtraction:** Real SANS reduction requires subtracting buffer/empty cell scattering and ambient dark counts, with rigorous Poisson error propagation. Current code only adds a single background term and never subtracts it.
5. **Contrast Matching Optimization:** The core-shell sphere example assumes the solvent match point ($6.681 \times 10^{-6}\text{\AA}^{-2}$) is known. The framework cannot currently optimize contrast variation designs (e.g. allocating beamtime across multiple $H_2O/D_2O$ contrast points).
6. **Package Structure & CLI Decoupling:** Reusable scientific library functions cannot be cleanly imported or tested independent of CLI entry points.
