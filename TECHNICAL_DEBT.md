# Technical Debt and Evidence-Based Risk Assessment

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Pre-Implementation Baseline  

---

## 1. Executive Summary and Debt Matrix

This catalog details the technical debt, scientific inaccuracies, structural deficiencies, and verification gaps identified during the read-only audit of the `SANS-experiment-design` repository.

### Classification Categories:
- **`FACT`**: Verifiable directly from code statements, syntax, or mathematical proofs.
- **`INFERENCE`**: Logical deduction derived from architectural patterns or execution behavior.
- **`HYPOTHESIS`**: Unconfirmed assumption regarding authorial intent or unobserved edge cases.
- **`UNKNOWN`**: Missing information requiring human scientific review.

### Severity Levels:
- **`CRITICAL`**: Invalidates scientific conclusions, produces false parameter uncertainties, or violates core physics.
- **`HIGH`**: Severe architectural, numerical, or verification deficiencies preventing reliable operation.
- **`MEDIUM`**: Deficiencies impacting scalability, maintainability, or data provenance.
- **`LOW`**: Cosmetic, dead code, or documentation inconsistencies.

---

### Technical Debt Summary Matrix

| ID | Title / Deficiency | Category | Severity | Type | Confidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TD-01** | Fisher Information Integration via Trapezoid Rule | Scientific Correctness | **CRITICAL** | `FACT` | `HIGH` |
| **TD-02** | Omission of Solid Angle and Volume Calibration Factor | Scientific / Units | **CRITICAL** | `FACT` | `HIGH` |
| **TD-03** | D-Optimality Subspace Ignores Nuisance Parameters | Mathematical Correctness | **CRITICAL** | `FACT` | `HIGH` |
| **TD-04** | Gradient Step Clamping Breaks for Negative/Zero Parameters | Numerical Robustness | **HIGH** | `FACT` | `HIGH` |
| **TD-05** | Instrumental Resolution Smearing ($dQ/Q$) Omitted | Scientific Validity | **HIGH** | `FACT` | `HIGH` |
| **TD-06** | Complete Absence of Automated Test Suite & CI | Verification | **HIGH** | `FACT` | `HIGH` |
| **TD-07** | Lack of Python Packaging and Monolithic Script Design | Architecture | **HIGH** | `FACT` | `HIGH` |
| **TD-08** | Toy Gaussian Flux Profile with Grid-Biased Normalization | Physical Modeling | **MEDIUM** | `FACT` | `HIGH` |
| **TD-09** | Background Subtraction Omitted in Forward Simulation | Data Integrity | **MEDIUM** | `FACT` | `HIGH` |
| **TD-10** | Factorial Combinatorial Complexity in Time Allocation | Performance / Scalability | **MEDIUM** | `FACT` | `HIGH` |
| **TD-11** | Unscaled Tikhonov Ridge in Covariance Inversion | Numerical Conditioning | **MEDIUM** | `FACT` | `HIGH` |
| **TD-12** | Missing Provenance and Execution Metadata in Outputs | Reproducibility | **MEDIUM** | `FACT` | `HIGH` |
| **TD-13** | Orphaned Reflectometry Prototype Script (`simulate_Fisher...`) | Dead Code / Hygiene | **LOW** | `FACT` | `HIGH` |

---

## 2. Detailed Findings and Remediation Plans

---

### TD-01: Fisher Information Integration via Trapezoid Rule
- **Description:** Both `simulate_sans_fisher_sweep.py` (L140) and `optimize_sans_experiment_design.py` (L178) apply `np.trapezoid(..., q)` to compute the total Fisher information across $Q$.
- **Affected Files:**
  - `simulate_sans_fisher_sweep.py`, line 140
  - `optimize_sans_experiment_design.py`, line 178
- **Evidence:**
  `fisher = np.trapezoid(fisher_density, q, axis=2)`
- **Impact:**
  Poisson counting measurements are statistically independent across discrete bins. Total Fisher information is the discrete sum $\mathcal{I} = \sum_k \mathcal{F}_k$. Integrating over $dq$ multiplies the Fisher matrix by units of $\text{\AA}^{-1}$, making posterior covariance $\Sigma = \mathcal{I}^{-1}$ scale with $\text{\AA}$ and artificially dependent on the arbitrary bin width $\Delta q$.
- **Recommended Action:**
  Replace `np.trapezoid(..., q)` with channel-wise summation: `np.sum(fisher_density, axis=2)`.
- **Required Verification:**
  Analytical scale-parameter test verifying $\mathcal{I}_{scale,scale} = N_{total}/scale^2$, and grid-refinement test confirming invariance of total information when doubling point density under constant incident flux.

---

### TD-02: Omission of Solid Angle and Volume Calibration Factor
- **Description:** Forward simulation multiplies macroscopic differential cross-section $I(q)$ [$\text{cm}^{-1}$] directly by incident monitor counts, omitting sample thickness $d$, sample illuminated area $A$, detector solid angle $\Delta\Omega(q)$, and detector efficiency $\epsilon$.
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 78–82
  - `optimize_sans_experiment_design.py`, lines 167–172
- **Evidence:**
  `mean_counts = (theory_i + config.background) * incident`
- **Impact:**
  Detected count rate is overstated by a factor of $10^5$ to $10^7$. Estimated parameter uncertainties (e.g. $\sigma_R = 1.03 \times 10^{-4}\ \text{\AA}$) are completely unphysical by 3 to 4 orders of magnitude.
- **Recommended Action:**
  Introduce an explicit calibration factor $K(q) = A_{sample} \cdot d_{sample} \cdot \Delta\Omega(q) \cdot \epsilon(q)$ into `InstrumentConfig` and `MeasurementConfig`.
- **Required Verification:**
  Verify detected count rates against realistic ISIS SANS benchmarks (e.g. $10^3$–$10^5$ counts/sec total on detector for standard 1 mm water/silica calibration runs).

---

### TD-03: D-Optimality Subspace Ignores Nuisance Parameters
- **Description:** In `optimize_sans_experiment_design.py`, evaluating D-optimality on a subset of parameters (`--target-params`) takes the log-determinant of the target submatrix of the Fisher matrix $\mathcal{I}_{target, target}$, rather than the inverse covariance submatrix $[\mathcal{I}^{-1}]_{target, target}$.
- **Affected Files:**
  - `optimize_sans_experiment_design.py`, lines 213–219
- **Evidence:**
  `target_fisher = fisher[np.ix_(target_indices, target_indices)]`  
  `sign, logdet = np.linalg.slogdet(target_fisher + ridge * np.eye(len(target_indices)))`
- **Impact:**
  The score completely ignores parameter correlation and uncertainty from nuisance parameters, violating the definition of $D_s$-optimality. (In contrast, A-optimality properly inverts the full Fisher matrix first).
- **Recommended Action:**
  Implement true $D_s$-optimality:
  `target_cov = covariance[np.ix_(target_indices, target_indices)]`  
  `score = -float(np.linalg.slogdet(target_cov)[1])`
- **Required Verification:**
  Unit tests comparing $D_s$-optimality scores with and without correlated nuisance parameters against known 2D Gaussian / linear regression analytical solutions.

---

### TD-04: Gradient Step Clamping Breaks for Negative/Zero Parameters
- **Description:** Parameter derivative calculations clamp `value - step` to $10^{-12}$ using `max(value - step, 1e-12)`.
- **Affected Files:**
  - `simulate_sans_fisher_sweep.py`, line 137
  - `optimize_sans_experiment_design.py`, lines 145–148
- **Evidence:**
  `params_minus[param_name] = max(value - step, 1e-12)`  
  `denominator = (value + step) - max(value - step, 1e-12)`
- **Impact:**
  Parameters that are negative or zero (e.g., negative SLD values for titanium/hydrogen, negative contrast differences $\Delta\rho$, zero background) have their backward step clamped to $+10^{-12}$, resulting in completely corrupted numerical gradients.
- **Recommended Action:**
  Implement a general numerical differentiation function that allows negative parameter steps while respecting physical parameter boundaries only where explicitly specified.
- **Required Verification:**
  Derivative tests with parameters centered at zero and negative values, compared against analytical derivatives.

---

### TD-05: Instrumental Resolution Smearing ($dQ/Q$) Omitted
- **Description:** `InstrumentConfig` defines `dq_over_q: float = 0.1`, but `evaluate_model` calls `sasmodels.direct_model.DirectModel` using `empty_data1D(q)` without resolution ($dx=0$).
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 58–63
  - `optimize_sans_experiment_design.py`, line 102
- **Evidence:**
  `data = empty_data1D(q)`  
  `calculator = DirectModel(data, model)`
- **Impact:**
  Calculates unsmeared intensities with infinitely sharp oscillations, causing unphysically high gradients and biased Fisher information.
- **Recommended Action:**
  Pass resolution array $dx = q \cdot (dQ/Q)$ into `Data1D` before invoking `DirectModel`.
- **Required Verification:**
  Verify that spherical form factor minima are smeared compared to the analytic unsmeared curve.

---

### TD-06: Complete Absence of Automated Test Suite & CI
- **Description:** The `tests/` directory contains only `AGENTS.md`. Running `pytest` discovers zero tests. There is no automated continuous integration pipeline.
- **Affected Files:**
  - Repository-wide
- **Evidence:**
  `pytest` execution reports `collected 0 items`.
- **Impact:**
  Any refactoring or bug fix risks regressions without detection. Scientific validity cannot be autonomously verified.
- **Recommended Action:**
  Establish a comprehensive test suite (characterisation, unit, integration, scientific validation) and GitHub Actions CI workflow.
- **Required Verification:**
  CI pipeline runs `pytest`, `ruff`, and `mypy` on all supported platforms.

---

### TD-07: Lack of Python Packaging and Monolithic Script Design
- **Description:** The repository consists of monolithic scripts at the root directory. There is no `pyproject.toml`, `setup.py`, or `src/` directory. Business logic, I/O, CLI parsing, and plotting are tightly coupled.
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`
  - `simulate_sans_fisher_sweep.py`
  - `optimize_sans_experiment_design.py`
- **Impact:**
  Code cannot be installed via `pip install .`, imported cleanly across projects, or tested modularly.
- **Recommended Action:**
  Create a modern `pyproject.toml` and migrate core logic into `src/sans_experiment_design/`.
- **Required Verification:**
  `pip install -e .` succeeds in a clean virtual environment and exposes console scripts.

---

### TD-08: Toy Gaussian Flux Profile with Grid-Biased Normalization
- **Description:** `flux_profile` synthesizes a Gaussian curve directly in $Q$-space and normalizes by `np.mean(profile)` across geometrically spaced $Q$ bins.
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 43–54
- **Impact:**
  Flux shape is unphysical for TOF and reactor instruments; arithmetic mean over geometric bins creates grid-density-dependent flux weighting.
- **Recommended Action:**
  Provide realistic instrument flux spectra (e.g. wavelength-dependent flux $\Phi(\lambda)$ mapped to $Q$) and normalize integrals physically.
- **Required Verification:**
  Grid refinement test confirming flux normalization invariance under varying bin density.

---

### TD-09: Background Subtraction Omitted in Forward Simulation
- **Description:** `simulate_counts` adds background counts into `total_reflected`, and `i_obs` is normalized by `total_incident`. The background is never subtracted.
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 86–96
- **Impact:**
  Simulated observed data $I_{obs}(q)$ asymptotically converges to $I_{theory}(q) + B_{incoh}$, rather than $I_{theory}(q)$.
- **Recommended Action:**
  Explicitly model sample, buffer, and empty cell measurements, applying standard SANS reduction subtraction and error propagation.
- **Required Verification:**
  Reduced simulated intensity converges to $I_{theory}(q)$ with properly propagated error bars.

---

### TD-10: Factorial Combinatorial Complexity in Time Allocation
- **Description:** `compositions(allocation_steps, len(configs))` exhaustively generates all $\binom{S+K-1}{K-1}$ partitions.
- **Affected Files:**
  - `optimize_sans_experiment_design.py`, lines 183–192, 248
- **Impact:**
  For $K > 3$ configurations or $S > 30$ steps, combinatorial explosion degrades performance or freezes execution.
- **Recommended Action:**
  Retain discrete compositions for small search spaces; add continuous optimization (SLSQP / convex optimization) for larger spaces.
- **Required Verification:**
  Benchmark timing for $K=5$ configurations under discrete vs continuous optimization.

---

### TD-11: Unscaled Tikhonov Ridge in Covariance Inversion
- **Description:** `covariance_from_fisher` regularizes the Fisher matrix by adding a constant scalar ridge `ridge * np.eye(N)` where default `ridge = 1e-12`.
- **Affected Files:**
  - `optimize_sans_experiment_design.py`, lines 194–198
- **Impact:**
  Parameters with different physical dimensions (e.g. radius in $\text{\AA}$ vs. SLD in $10^{-6}\text{\AA}^{-2}$) produce Fisher elements differing by many orders of magnitude. A constant scalar ridge does not condition disparate parameter blocks equally.
- **Recommended Action:**
  Scale Fisher matrix by parameter diagonals prior to inversion or apply relative Tikhonov regularization $\mathcal{I} + \epsilon \operatorname{diag}(\mathcal{I})$.
- **Required Verification:**
  Inversion conditioning test on poorly scaled parameter matrices.

---

### TD-12: Missing Provenance and Execution Metadata in Outputs
- **Description:** Generated ASCII `.dat` tables contain only column names in a single-line comment header.
- **Affected Files:**
  - `simulate_nonmagnetic_sans_sasview.py`, lines 112–117
  - `optimize_sans_experiment_design.py`, lines 334–341
- **Impact:**
  Outputs lack traceability: model name, parameters, units, timestamp, random seed, and git commit hash are absent.
- **Recommended Action:**
  Implement standardized metadata header blocks for all exported ASCII files.
- **Required Verification:**
  Test parser verifying round-trip extraction of metadata from simulated ASCII files.

---

### TD-13: Orphaned Reflectometry Prototype Script (`simulate_Fisher...`)
- **Description:** `simulate_Fisherinformation_Jos_SANS.py` is an unmaintained neutron reflectometry script requiring unlisted packages (`refnx`, `refl1d`) and referencing non-existent data files.
- **Affected Files:**
  - `simulate_Fisherinformation_Jos_SANS.py`
- **Impact:**
  Misleading script name suggests SANS Fisher simulation, confusing users and contributors.
- **Recommended Action:**
  Quarantine to a legacy archive or remove from the active repository.
- **Required Verification:**
  Verify repository tests pass cleanly without requiring `refnx` or `refl1d`.
