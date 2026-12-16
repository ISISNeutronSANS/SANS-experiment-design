# Prioritised Rehabilitation Roadmap

**Repository:** `SANS-experiment-design`  
**Audit Date:** December 2026  
**Auditor:** Autonomous Scientific Code Auditor & Architect  
**Status:** Read-Only Audit Complete — Awaiting Authorization for Implementation  

---

## 1. Architectural Component Decisions

In accordance with Phase 4 of `REHABILITATION.md`, repository components are evaluated and assigned architectural lifecycle decisions:

| Component | Current Role | Decision | Rationale |
| :--- | :--- | :--- | :--- |
| `simulate_nonmagnetic_sans_sasview.py` | Forward SANS simulation CLI | **REFACTOR** | Forward simulation using `sasmodels` is conceptually sound, but must be decoupled from CLI parsing, updated with instrumental resolution smearing, and augmented with physical calibration prefactors ($K = A d \Delta\Omega \epsilon$). |
| `simulate_sans_fisher_sweep.py` | 1D parameter sensitivity sweep | **REFACTOR** | Useful diagnostic sensitivity analysis, but the Fisher calculation must be corrected from trapezoidal integration to channel summation, and gradients made robust to negative/zero parameters. Core logic must be migrated to the core package. |
| `optimize_sans_experiment_design.py` | HOGBEN-style multi-configuration optimizer | **REFACTOR / REDESIGN** | The multi-configuration allocation concept is valid. However, the Fisher calculation must be redesigned (channel summation instead of trapezoid), $D_s$-optimality corrected to evaluate target parameter covariance, and search algorithms decoupled from CLI. |
| `simulate_Fisherinformation_Jos_SANS.py` | Reflectometry simulation prototype | **REPLACE / DEPRECATE** | Orphaned reflectometry script requiring unlisted packages (`refnx`, `refl1d`) and missing data files. It contains zero SANS code and confuses users. Recommend archiving or removal. |
| Subdirectories (`docs/`, `reduction/`, `scientific/`, `tests/`) | Governance scaffolding | **RETAIN** | Retain existing component structure and populate with real package modules, unit tests, and documentation. |

---

## 2. Prioritised Rehabilitation Tasks

The roadmap is structured into independent, reviewable tasks. Each task must be executed on a dedicated Git branch with comprehensive tests before merging into `main`.

---

### Task 0: Foundation & Packaging Infrastructure
- **Branch:** `feature/packaging-and-tooling`
- **Objective:** Establish modern Python packaging standards, virtual environment configuration, and test tooling without altering production code behavior.
- **Affected Components:** Root configuration (`pyproject.toml`, `requirements.txt`, `.gitignore`, `.gitattributes`).
- **Dependencies:** None.
- **Acceptance Criteria:**
  - Modern `pyproject.toml` created following PEP 517/621, specifying package metadata, dependencies, and entry points.
  - Source directory `src/sans_experiment_design/` established with `__init__.py`.
  - Development tools (`pytest`, `ruff`, `mypy`) configured.
  - `pip install -e .` succeeds in a clean environment.
- **Verification Strategy:**
  - Automated smoke test verifying package import and version discovery.
  - `pytest` executes cleanly and discovers the test suite.
- **Complexity / Risk:** Low / Minimal Risk.

---

### Task 1: Characterisation Test Baseline
- **Branch:** `test/characterisation-baseline`
- **Objective:** Freeze existing behavior with automated characterisation tests covering all CLI scripts and output tables before making any algorithmic changes.
- **Affected Components:** `tests/characterisation/`, test fixtures.
- **Dependencies:** Task 0.
- **Acceptance Criteria:**
  - Automated characterisation tests reproduce existing outputs:
    - `cylinder_simulated.dat`
    - `sphere_radius_fisher_summary.dat`
    - `core_shell_d2o_example_best_design.json`
    - `core_shell_d2o_example_best_simulated.dat`
  - Tests record existing behavior (even defective behavior) to guarantee intentional drift tracking during subsequent refactoring.
- **Verification Strategy:**
  - Bitwise or tight numerical tolerance comparison ($\epsilon < 10^{-10}$) against committed `.dat` and `.json` reference files.
- **Complexity / Risk:** Medium / Low Risk.

---

### Task 2: Core Scientific Corrections (Fisher Summation & Calibration Factor)
- **Branch:** `fix/fisher-summation-and-calibration`
- **Objective:** Resolve Critical Deficiencies TD-01 and TD-02 by replacing trapezoid integration with discrete channel summation in Fisher calculations and adding physical calibration prefactors.
- **Affected Components:**
  - `simulate_sans_fisher_sweep.py`
  - `optimize_sans_experiment_design.py`
  - `simulate_nonmagnetic_sans_sasview.py`
- **Dependencies:** Task 1.
- **Acceptance Criteria:**
  - `fisher = np.trapezoid(...)` replaced with discrete channel summation $\mathcal{I} = \sum_k \mathcal{F}_k$.
  - Fisher matrix units are verified to be $[\theta_i]^{-1} [\theta_j]^{-1}$ (dimensionally independent of $Q$).
  - Physical calibration prefactor $K(q) = A_{sample} \cdot d_{sample} \cdot \Delta\Omega(q) \cdot \epsilon(q)$ introduced, scaling cross-section $\text{cm}^{-1}$ to physical detected counts.
  - Parameter uncertainties scaled to realistic experimental values ($\sigma_R \approx 0.1$–$1.0\ \text{\AA}$ instead of $10^{-4}\ \text{\AA}$).
- **Verification Strategy:**
  - Unit tests verifying invariance of total Fisher information under grid refinement (doubling $N_q$ with fixed total flux).
  - Scale parameter analytical Fisher test: $\mathcal{I}_{scale,scale} = N_{detected} / scale^2$.
- **Complexity / Risk:** Medium / High Risk Reduction.

---

### Task 3: Statistical Optimization Engine ($D_s$-Optimality & Robust Gradients)
- **Branch:** `fix/ds-optimality-and-derivatives`
- **Objective:** Resolve Critical Deficiencies TD-03, TD-04, and TD-11 by implementing true $D_s$-optimality via Schur complement, fixing finite difference clamping for negative/zero parameters, and adding relative Tikhonov regularization.
- **Affected Components:**
  - `optimize_sans_experiment_design.py`
  - `simulate_sans_fisher_sweep.py`
- **Dependencies:** Task 2.
- **Acceptance Criteria:**
  - When `--target-params` is a subset of `--fisher-params`, D-optimality computes $-\ln\det([\mathcal{I}^{-1}]_{target, target})$, accounting for nuisance parameter correlations.
  - Numerical differentiation supports negative parameter values without clamping backward steps to $+10^{-12}$.
  - Relative Tikhonov regularization scales diagonally with parameter variances.
- **Verification Strategy:**
  - Compare $D_s$-optimality against analytical 2D correlated Gaussian benchmark.
  - Test numerical differentiation on negative SLD parameters ($\rho < 0$) against central difference ground truth.
- **Complexity / Risk:** Medium / High Risk Reduction.

---

### Task 4: SANS Instrument Physics & Resolution Smearing
- **Branch:** `feature/instrument-resolution-and-flux`
- **Objective:** Resolve High Deficiencies TD-05 and TD-08 by enabling $dQ/Q$ instrumental resolution smearing in SasView model evaluation and providing physical flux spectra.
- **Affected Components:**
  - `simulate_nonmagnetic_sans_sasview.py`
  - `optimize_sans_experiment_design.py`
- **Dependencies:** Task 3.
- **Acceptance Criteria:**
  - `Data1D.dx` populated with $q \cdot (dQ/Q)$ before passing into `DirectModel`, producing smeared intensities.
  - Form factor minima are realistically broadened.
  - Physical wavelength-Q flux profile options added (e.g. TOF cold source spectrum).
- **Verification Strategy:**
  - Verify that smeared sphere form factor oscillations are dampened relative to unsmeared analytical curve.
  - Verify flux profile normalization is invariant across varying geometric $Q$ grids.
- **Complexity / Risk:** Medium / Moderate Risk.

---

### Task 5: Package Modularization & Architecture Refactoring
- **Branch:** `refactor/modular-package-architecture`
- **Objective:** Migrate monolithic scripts into a clean, decoupled library layout in `src/sans_experiment_design/` while maintaining CLI backwards compatibility.
- **Affected Components:**
  - `src/sans_experiment_design/core/`
  - `src/sans_experiment_design/simulation/`
  - `src/sans_experiment_design/fisher/`
  - `src/sans_experiment_design/optimization/`
  - `src/sans_experiment_design/io/`
  - `src/sans_experiment_design/cli/`
  - Top-level scripts (`simulate_*.py`, `optimize_*.py`) converted to thin CLI wrappers or entrypoints.
- **Dependencies:** Tasks 0–4.
- **Acceptance Criteria:**
  - Core scientific logic separated from CLI, formatting, and plotting logic.
  - Top-level CLI commands execute identically to original commands.
  - Library can be imported programmatically (`from sans_experiment_design.simulation import simulate_sans`).
- **Verification Strategy:**
  - Full suite of characterisation and integration tests pass without regression.
  - Static typing passes cleanly via `mypy`.
- **Complexity / Risk:** High / Moderate Risk.

---

### Task 6: Scientific Validation Suite & Analytical Benchmarks
- **Branch:** `test/scientific-validation-benchmarks`
- **Objective:** Establish formal scientific validation tests ensuring physical invariants, limiting cases, and analytical benchmarks are continuously checked.
- **Affected Components:** `tests/scientific/`.
- **Dependencies:** Task 5.
- **Acceptance Criteria:**
  - Analytical sphere form factor derivative tests ($\epsilon_{rel} < 10^{-4}$).
  - Scale parameter Fisher information exact match.
  - Guinier regime limiting case test ($q \to 0$).
  - Porod regime asymptotic power-law test ($q \to \infty$).
- **Verification Strategy:**
  - Dedicated `pytest -m scientific` test suite executing with rigorous tolerances.
- **Complexity / Risk:** Medium / High Confidence Guarantee.

---

### Task 7: Data Provenance, Documentation & Quarantine of Legacy Code
- **Branch:** `docs/provenance-and-cleanup`
- **Objective:** Add rich metadata headers to all output tables, update documentation and release notes, and archive/quarantine orphaned reflectometry code.
- **Affected Components:**
  - `README.md`
  - `docs/`
  - Output serializers (`ascii.py`, `json_report.py`)
  - `simulate_Fisherinformation_Jos_SANS.py`
- **Dependencies:** Task 6.
- **Acceptance Criteria:**
  - Output ASCII `.dat` tables include full metadata header: model, parameters, timestamp, git commit, seed, instrument settings.
  - `simulate_Fisherinformation_Jos_SANS.py` quarantined or removed, resolving missing dependency issues.
  - User documentation and tutorials updated in `docs/`.
  - Release notes drafted following `ReleaseNotesGuides.md`.
- **Verification Strategy:**
  - Markdown link checks and example script execution verification.
- **Complexity / Risk:** Low / High Usability Impact.

---

## 3. Unresolved Questions Requiring Human Input

Before proceeding to implementation, guidance is requested on the following strategic and scientific questions:

1. **ISIS Instrument Presets:** Which specific ISIS SANS instruments (e.g. SANS2D, LOQ, Larmor, Zoom) should have predefined instrument configuration presets in the library?
2. **Default Sample & Solid Angle Parameters:** What standard sample thickness (e.g. 1 mm or 2 mm cuvette) and detector solid angle convention should be established as default values?
3. **Contrast Matching Design Scope:** Should beamtime allocation optimization be extended to simultaneously optimize sample contrast variation (e.g. discrete or continuous $H_2O / D_2O$ solvent ratio selection)?
4. **Legacy Reflectometry Script Disposition:** Should `simulate_Fisherinformation_Jos_SANS.py` be permanently deleted from the repository, or moved into a dedicated `legacy/` or `archive/` folder?
